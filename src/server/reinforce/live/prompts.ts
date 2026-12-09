import type { LiveConfig, LiveEvidence, LivePolicyVersion, ReinforceRun, RewardRule } from '../../../shared/reinforce';
import { formatSignalSummary } from '../../../shared/reinforceSignals';
import type { EvaluationWindow } from './evaluate';
import { liveOrderCap, missionLimitsLine } from './mission';
import { liveRelPaths, sourceTagFor, type LiveRuntime } from './paths';

/**
 * Builder, reflection and judge prompts for LIVE runs (SPEC-PHASE3.md §9.1), decision visibility (§12: every act()
 * return explains itself, one canonical SIGNAL_WEIGHTS / THRESHOLDS place, a ```signals summary block) and the prompt
 * side of autopilot (§13.1.2 previous attempt, §13.1.5 exploration hint, §13.1.6 REWARD_DELAY_STEPS).
 */

/** SPEC-PHASE3.md §18.5: a change is judged over at least this many episodes (holdout replay, then shadowing). */
export const EVALUATION_EPISODES = 3;

export interface PromptPair {
  system: string;
  user: string;
}

const REWARD_DELAY_MIN = 1;
const REWARD_DELAY_MAX = 5000;

/**
 * The reward delay in force for prompts: the delay the reward module declared (`autopilotState.declaredRewardDelay`,
 * SPEC-PHASE3.md §13.1.6) when `rewardDelayAuto` is on, else `cfg.rewardDelaySteps`.
 */
export function effectiveRewardDelay(run: ReinforceRun | null | undefined, cfg: LiveConfig): number {
  const declared = run?.autopilotState?.declaredRewardDelay;
  if (cfg.rewardDelayAuto !== false && typeof declared === 'number' && Number.isFinite(declared)) {
    return Math.min(REWARD_DELAY_MAX, Math.max(REWARD_DELAY_MIN, Math.round(declared)));
  }
  return cfg.rewardDelaySteps;
}

/**
 * "Learn how to <objective> — as well as possible." without doubling a "learn (how) to" the objective already starts
 * with (drafts from chat often phrase it that way).
 */
export function objectiveLine(objective: string, max = 4000): string {
  const text = clipText(objective.trim(), max);
  const bare = text.replace(/^(?:learn(?:ing)?\s+(?:how\s+)?to\s+)+/i, '');
  return `Learn how to ${bare || text} — as well as possible.`;
}

/** A fenced ```signals block (JSON array, most important first) — the shape asked for in NOTES.md and final messages. */
export function signalsBlockExample(): string {
  return [
    '```signals',
    '[',
    '  {"name": "edge_pct", "role": "entry filter: trade only when the edge is above threshold_pct", "weight": 0.6},',
    '  {"name": "momentum", "role": "direction confirmation over the last 3 observations", "weight": 0.3},',
    '  {"name": "book_imbalance", "role": "sizing: halve the stake when below 0.1", "weight": 0.1}',
    ']',
    '```',
  ].join('\n');
}

/** SPEC-PHASE3.md §12.1: every act() return carries reasoning + signals (+ traded); the 6-line example per runtime. */
function decisionExplanationLines(runtime: LiveRuntime, cfg: LiveConfig): string[] {
  const py = runtime === 'python';
  const example = py
    ? [
        '```python',
        '# EVERY act() return — trades AND holds — explains itself (6 lines to copy):',
        'return {',
        '    "action": "HOLD",                                                   # or the order you executed (side, amount, source, response)',
        '    "reasoning": "Down edge 1.1% is below the 3% threshold — holding",  # one plain sentence: why this decision',
        '    "signals": {"edge_pct": 1.1, "threshold_pct": 3, "momentum": "down", "book_imbalance": 0.18},  # the named values you looked at',
        '    "traded": False,                                                    # True only when this decision is a trade',
        '}',
        '```',
      ].join('\n')
    : [
        '```js',
        '// EVERY act() return — trades AND holds — explains itself (6 lines to copy):',
        'return {',
        "  action: 'HOLD',                                                    // or the order you executed (side, amount, source, response)",
        "  reasoning: 'Down edge 1.1% is below the 3% threshold — holding',  // one plain sentence: why this decision",
        "  signals: { edge_pct: 1.1, threshold_pct: 3, momentum: 'down', book_imbalance: 0.18 },  // the named values you looked at",
        '  traded: false,                                                     // true only when this decision is a trade',
        '};',
        '```',
      ].join('\n');
  const dictName = py ? 'module-level dicts `SIGNAL_WEIGHTS = {...}` and/or `THRESHOLDS = {...}` at the top of policy.py' : 'top-level objects `export const SIGNAL_WEIGHTS = {...}` and/or `export const THRESHOLDS = {...}` at the top of policy.mjs';
  const tradedRule =
    cfg.actionMode === 'live'
      ? '`"traded"`: in LIVE mode (`LOCALCLAUDE_ACTION_MODE` is `live`) `true` only when the order request was sent and accepted (a rejected or failed request is not a trade — keep the API response in the action so the rejection is visible). Outside live mode (dry runs, replays, shadow tests) do NOT send the order — the harness blocks it anyway — and return `"traded": true` for every decision to trade, so the tests see what the policy would do. Every hold returns `false`.'
      : '`"traded": true` whenever the decision is a trade (the order you would place — this run acts in shadow mode, so nothing is sent); every hold returns `false`.';
  return [
    `- DECISION VISIBILITY (the user reads every step): each act() return must carry \`reasoning\` (one plain sentence — for a hold say WHY NOT, e.g. "Down edge 1.1% below 3% threshold — holding") and \`signals\` (a flat object of the named values you looked at: numbers, strings or booleans, no nesting). A decision without both is treated as unexplained.\n${example}`,
    `- ${tradedRule}`,
    `- CHECKLIST (the user sees it as check boxes next to the live chart): also return \`checks\` — every rule act() evaluates, in the order it evaluates them, as ${py ? '`[{"rule": "Edge ≥ 0.15", "ok": False, "value": 0.042}, …]`' : '`[{ rule: "Edge ≥ 0.15", ok: false, value: 0.042 }, …]`'} — \`ok\` ${py ? '`None`' : '`null`'} for a rule not evaluated because an earlier one already decided; include the rule that picks WHAT to do (e.g. which side). A trade means every check is ok; the first failing check is the reason for a hold.`,
    `- ONE canonical place for "what matters": keep ${dictName} that list the named values the policy trades on (weights / thresholds by signal name), read them from there in act(), and use the SAME names as keys of \`signals\`. This is what the run reports as "what the policy currently believes matters"; a version without it cannot explain itself.`,
  ];
}

const TRADING_WORDS = /\b(?:trad(?:e|es|ing)|buy|sell|order|bet|position)/i;

/** The objective or the rules are about trading (buy / sell / orders / positions). */
export function isTradingConfig(cfg: LiveConfig): boolean {
  return TRADING_WORDS.test(`${cfg.objective}\n${cfg.rewardRules.map((r) => r.description).join('\n')}\n${cfg.mission ?? ''}`);
}

/** §21.1: the extra data sources as observation keys, for builders ('' when the run has none). */
export function dataSourcesSection(cfg: LiveConfig): string {
  const sources = (cfg.dataSources ?? []).filter((d) => d.enabled !== false);
  if (!sources.length) return '';
  const lines = sources.map((d) => {
    const rss = d.kind === 'rss' ? `; headlines[]${d.sentiment ? ', sentiment −1…1, summary, topics' : ''}` : '';
    return `- \`context.${d.id}\` — ${clipText(d.note ?? d.label, 200)} (${d.kind}, every ${d.everySeconds} s; \`context.${d.id}_at\` = epoch ms of the last update${rss})`;
  });
  return `# Extra data in every observation (\`context\`)\n${lines.join('\n')}\nThese arrive at their own cadence (a value can be minutes old — check \`_at\`) and may be missing at the start. Treat them as context signals: use one in a rule only after the evidence shows it moves the win rate.`;
}

/** SPEC-PHASE3.md §18: the mission every builder reads first (empty when the run has none yet). */
export function missionSection(cfg: LiveConfig): string {
  const text = cfg.mission?.trim();
  const facts = cfg.baseFacts ?? [];
  if (!text && !facts.length) return '';
  const limits = missionLimitsLine(cfg);
  const locked = cfg.baseLocked !== false;
  return [
    text ? `# Mission — always follow it (it overrides your own ideas)\n${clipText(text, 4000)}${limits ? `\nLimits: ${limits}.` : ''}` : '',
    facts.length
      ? `# Base facts — how the environment works (looked up by the run; ✓ confirmed in the docs or the data, ? not confirmed)\n${facts
          .slice(0, 20)
          .map((f) => `- ${f.verified ? '✓' : '?'} ${clipText(f.text, 300)} (${clipText(f.source, 120)})`)
          .join('\n')}`
      : '',
    // §19.4: builders never work around the base — they say so, and the user decides
    locked
      ? '# The base is fixed\nThe mission, the limits, the base facts and the reward rules are fixed — only the user changes them. If you are sure one of them is wrong, do not work around it: add ONE line `Base change proposal: <what should change and why>` to NOTES.md. The user sees it and decides.'
      : '',
  ]
    .filter(Boolean)
    .join('\n\n');
}

/** §18.2: what a trading policy must do on every observation so it does not re-enter or drain the budget. */
function positionDisciplineLines(cfg: LiveConfig): string[] {
  if (!isTradingConfig(cfg)) return [];
  const limits = missionLimitsLine(cfg);
  const cap = liveOrderCap(cfg);
  return [
    `- POSITION DISCIPLINE: act() runs on EVERY observation (here every ${cfg.intervalSeconds} s), but a real position is opened rarely${limits ? ` (${limits})` : ''}. Keep your own record of the positions you opened (the round / market id and the time) — record it when you DECIDE to trade, also outside live mode — and read what you hold and the available cash from the environment before an order. Never open another position once the limit for the current round is reached, never order more than the available cash, never send an order while one is pending. Waiting, and skipping a whole round, are normal decisions.`,
    '- Keep the entry rules as named presets in `params.json` next to the policy (e.g. `{"entry_window_s": [60, 240], "min_edge_pct": 0.05, "max_price": 0.7, "stake_usd": 10}`) and read them from `self.params` / `policy.params` — improvement cycles tune these values without rewriting the code.',
    ...(cap ? [`- Safety net: in live mode the harness blocks orders to the environment beyond ${cap.cap} within any ${cap.windowSeconds} s — never rely on it; a policy that hits it trades far too often.`] : []),
  ];
}

/** SPEC-PHASE3.md §12.2: the ```signals block in NOTES.md and in the final message. */
function signalSummaryRequirement(notesPath: string): string {
  return [
    `- \`${notesPath}\` must END with a fenced \`\`\`signals block: a JSON array of the signals the policy actually uses, in order of importance, each with \`name\` (the key used in \`signals\` / SIGNAL_WEIGHTS), \`role\` (one clause on what it does) and \`weight\` (a number, or null for thresholds). Example:`,
    signalsBlockExample(),
    '- Your FINAL message must contain the same ```signals block (the run stores it as the version\'s signal summary and shows what changed versus the previous version).',
  ].join('\n');
}

/** SPEC-PHASE3.md §13.1.6: delayed outcomes → REWARD_DELAY_STEPS + counterfactual rewards. */
function rewardDelayLines(runtime: LiveRuntime, cfg: LiveConfig, run: ReinforceRun | null): string[] {
  const py = runtime === 'python';
  const delay = effectiveRewardDelay(run, cfg);
  const auto = cfg.rewardDelayAuto !== false;
  const declaration = py ? '`REWARD_DELAY_STEPS = N` (a module-level constant)' : '`export const REWARD_DELAY_STEPS = N`';
  // the example uses the run's own rule ids so it can be copied as-is
  const plus = cfg.rewardRules.find((r) => r.sign === '+')?.id ?? 'profit';
  const minus = cfg.rewardRules.find((r) => r.sign === '-')?.id ?? 'loss';
  const example = py
    ? [
        '```python',
        '# reward.py — delayed reward: a buy at step t settles ~40 observations later',
        'REWARD_DELAY_STEPS = 40   # the harness calls reward(history, t) once observation t+40 has arrived',
        '',
        'def reward(history, t):',
        '    step = history[t]                 # the decision being scored (observation + action)',
        '    outcome = history[-1]             # ~40 steps later: settlement / fill is known here',
        '    action = step.get("action") or {}',
        '    went_up = outcome["observation"]["settled_side"] == "Up"   # adapt to the real fields',
        '    if action.get("traded"):',
        '        won = (action.get("side") == "Up") == went_up',
        `        return {"breakdown": {"${plus}": 1.0 if won else 0.0, "${minus}": 0.0 if won else 1.0}}`,
        '    # a hold is scored counterfactually with SMALLER magnitudes: did skipping the trade avoid a loss or miss a win?',
        '    skipped_side = step["observation"].get("edge_side", "Up")   # the trade the policy would have taken',
        '    would_have_won = (skipped_side == "Up") == went_up',
        `    return {"breakdown": {"${plus}": 0.0 if would_have_won else 0.25, "${minus}": 0.25 if would_have_won else 0.0}}`,
        '```',
      ].join('\n')
    : [
        '```js',
        '// reward.mjs — delayed reward: a buy at step t settles ~40 observations later',
        'export const REWARD_DELAY_STEPS = 40; // the harness calls reward(history, t) once observation t+40 has arrived',
        '',
        'export function reward(history, t) {',
        '  const step = history[t];              // the decision being scored (observation + action)',
        '  const outcome = history[history.length - 1]; // ~40 steps later: settlement / fill is known here',
        '  const action = step.action ?? {};',
        "  const wentUp = outcome.observation.settled_side === 'Up'; // adapt to the real fields",
        '  if (action.traded) {',
        "    const won = (action.side === 'Up') === wentUp;",
        `    return { breakdown: { ${plus}: won ? 1 : 0, ${minus}: won ? 0 : 1 } };`,
        '  }',
        '  // a hold is scored counterfactually with SMALLER magnitudes: did skipping the trade avoid a loss or miss a win?',
        "  const skippedSide = step.observation.edge_side ?? 'Up'; // the trade the policy would have taken",
        "  const wouldHaveWon = (skippedSide === 'Up') === wentUp;",
        `  return { breakdown: { ${plus}: wouldHaveWon ? 0 : 0.25, ${minus}: wouldHaveWon ? 0.25 : 0 } };`,
        '}',
        '```',
      ].join('\n');
  return [
    `- DELAYED OUTCOMES: when the result of an action is only known later (a settlement, a fill, a next-period value), declare the delay in the reward module with ${declaration} — the number of observations between a decision and the observation that shows its outcome — and compute the reward from those later observations. Estimate N from the data cadence (e.g. a 5-minute settlement at one observation every ${cfg.intervalSeconds} s → N ≈ ${Math.max(1, Math.round(300 / Math.max(1, cfg.intervalSeconds)))}); bound it to ${REWARD_DELAY_MIN}–${REWARD_DELAY_MAX}.`,
    auto
      ? `- The harness reads REWARD_DELAY_STEPS when the reward module loads and the run adopts it automatically (currently in force: ${delay} step(s)); the replay, dry run and reward tests use it too unless a --delay is given. Without a declaration the run keeps its configured delay of ${cfg.rewardDelaySteps} step(s).`
      : `- The user fixed the reward delay at ${cfg.rewardDelaySteps} step(s) (automatic delay is off) — a REWARD_DELAY_STEPS declaration is recorded but does not change it; write the reward for that horizon.`,
    `- Score holds too: a hold earns the counterfactual reward of the trade it skipped (a small \`${plus}\` magnitude when skipping avoided a loss, a small \`${minus}\` magnitude when it missed a win — smaller than a real trade's, so acting on a real edge still pays more than waiting), so the policy learns WHEN to trade, not only which side. Reward code must never read observations later than history[-1].\n${example}`,
  ];
}

/**
 * SPEC-PHASE3.md §13.1.5: after `consecutiveRejections` challengers that did not beat the champion, the next builder is
 * asked for a materially different approach (empty string when there is nothing to say).
 */
export function explorationHint(consecutiveRejections: number): string {
  const n = Math.floor(Number(consecutiveRejections));
  if (!Number.isFinite(n) || n <= 0) return '';
  const versions = n === 1 ? 'The last version did' : `The last ${n} versions did`;
  const ideas = [
    'change WHAT it trades on (a different signal family: order-book / flow / time-in-round instead of price momentum, or the other way round)',
    'change WHEN it trades (entry timing, holding period, exit rules) rather than tweaking thresholds again',
    'change the METHOD (a learned model on the recorded data instead of hand rules, or simple robust rules instead of a fragile model)',
    'change the SIZING (fewer, larger, higher-confidence trades — or the opposite)',
  ];
  const strength =
    n >= 4
      ? 'Do NOT submit another small parameter tweak of the champion — copy nothing from it except the harness plumbing, and name the new approach on the first line of NOTES.md.'
      : n >= 2
        ? 'Small parameter tweaks of the champion have not worked; pick one of these and change it substantially.'
        : 'Prefer a real change over another threshold tweak.';
  return `${versions} not beat the champion — try a materially different approach: ${ideas.join('; ')}. ${strength}`;
}

/**
 * SPEC-PHASE3.md §13.1.2: attempt n+1's builder prompt starts with what went wrong in attempt n (reason + failing
 * output tail). Empty string when there is no reason.
 */
export function previousAttemptBlock(reason: string, outputTail: string): string {
  const why = (reason ?? '').trim();
  const tail = (outputTail ?? '').trim();
  if (!why && !tail) return '';
  const lines = ['# Previous attempt failed', clipText(why || 'The previous attempt did not produce a working version.', 2500)];
  if (tail) lines.push('', 'Output tail of the failing step:', '```', clipText(tail.replace(/```/g, "'''"), 4000), '```');
  lines.push(
    '',
    'Fix the cause of this failure FIRST (read the error, reproduce it with the command it came from, correct the code), then continue with the tasks below. Do not repeat the same steps unchanged — if the same error appears again, take a different route.',
  );
  return lines.join('\n');
}

export interface FeedRepairPromptInput {
  cfg: LiveConfig;
  runtime: LiveRuntime;
  run: ReinforceRun | null;
  /** what broke (feed error / stall detail) */
  error: string;
  /** recent feed output, if any */
  outputTail?: string | null;
  /** a command that reads the feed for a few seconds, if the engine has one */
  testCommand?: string | null;
  /**
   * poll_command / stream_command feeds whose command runs a script inside the project: the workspace-relative path of
   * that script (the file to fix instead of the agent-built adapter)
   */
  scriptPath?: string | null;
  /** §15.1: the environment interface, when the run has one */
  environmentInterface?: EnvironmentInterfaceInfo | null;
}

/**
 * SPEC-PHASE3.md §13.1.3: re-run only the feed part of setup in a new builder session — for the agent-built adapter
 * or, with `scriptPath`, for the workspace script a poll_command / stream_command feed runs.
 */
export function buildFeedRepairPrompt(input: FeedRepairPromptInput): string {
  const { cfg, runtime } = input;
  const rel = liveRelPaths(runtime, cfg.policyDir);
  const iface = input.environmentInterface ?? null;
  const tail = (input.outputTail ?? '').trim();
  const script = (input.scriptPath ?? '').trim();
  const kind = cfg.feed.kind;
  const command = kind === 'poll_command' || kind === 'stream_command' ? cfg.feed.command : '';
  let fix: string;
  if (script && kind === 'poll_command') {
    fix = `Fix \`${script}\` (run by the feed command \`${command}\` every ${cfg.intervalSeconds} s) so that one run prints exactly ONE JSON observation (as the whole stdout or its last line) and exits with code 0 again, in the SAME observation shape as before (the policies and the reward function depend on it — compare with \`${rel.samples}\`). Handle HTTP errors and missing fields inside the script: retry briefly, never print partial JSON.`;
  } else if (script && kind === 'stream_command') {
    fix = `Fix \`${script}\` (started by the feed command \`${command}\`) so it prints ONE JSON observation per line to stdout again (flush after every line), about every ${cfg.intervalSeconds} s, in the SAME observation shape as before (the policies and the reward function depend on it — compare with \`${rel.samples}\`). Handle disconnects and HTTP errors inside the script: retry with back-off, never exit.`;
  } else {
    fix = `Fix \`${rel.feed}\` so it prints ONE JSON observation per line to stdout again (flush after every line), about every ${cfg.intervalSeconds} s (LOCALCLAUDE_INTERVAL_SECONDS), in the SAME observation shape as before (the policies and the reward function depend on it — compare with \`${rel.samples}\`).${
      iface ? ` Read through \`env_client.state()\` (\`${iface.clientPath}\`, same folder) — fix the client's read function when the API changed.` : ''
    } Handle disconnects and HTTP errors inside the adapter: retry with back-off, never exit.`;
  }
  const test =
    kind === 'poll_command' && script
      ? `Run the command once (\`${command}\`), confirm it prints one valid JSON observation, and do not leave any process running.`
      : `Run it briefly${input.testCommand ? ` (\`${input.testCommand}\`)` : ''}, confirm at least 3 observations appear, then stop it. Do not start, stop or restart anything else.`;
  return [
    'You are repairing the feed of a LIVE reinforcement run (Somnus AI DevTool Reinforce · Live). Work autonomously — nobody will answer questions. Act with tool calls.',
    `# The feed ${script ? 'script' : 'adapter'} stopped working\n${clipText(input.error.trim() || 'The feed delivered no observations.', 2500)}${tail ? `\n\nRecent feed output:\n\`\`\`\n${clipText(tail.replace(/```/g, "'''"), 3000)}\n\`\`\`` : ''}`,
    `# Data\n${describeFeed(cfg)}. New observations must arrive about every ${cfg.intervalSeconds} s.`,
    environmentSection(input.run),
    environmentInterfaceSection(iface, runtime),
    projectRulesSection(runtime, cfg, iface),
    `# Your tasks\n1. ${fix}\n2. ${test}\n3. ${NO_GAMING_LINE}\n4. Finish with a short report: the cause, what you changed, what you deliberately did not change, the observations you saw.`,
  ]
    .filter(Boolean)
    .join('\n\n');
}

export interface RewardRepairPromptInput {
  run: ReinforceRun;
  cfg: LiveConfig;
  runtime: LiveRuntime;
  commands: HarnessCommands;
  /** the error the reward function raised on live observations */
  error: string;
  /** consecutive live observations it failed on */
  failures: number;
  /** recent live observations it failed on (compact JSON in the prompt) */
  samples: unknown[];
  /**
   * §18.4: not an error — every reward is the same although the champion traded: the reward cannot see outcomes.
   * `reads`: outcome-like fields it reads from the action (e.g. "pnl").
   */
  blind?: { trades: number; rewarded: number; value: number | null; reads: string[]; why?: 'start' | 'audit'; note?: string } | null;
  previousAttempt?: PreviousAttempt | null;
  /** §15.1: the environment interface, when the run has one */
  environmentInterface?: EnvironmentInterfaceInfo | null;
}

/**
 * SPEC-PHASE3.md §13.1.3: the reward module passed its tests and the dry run but fails on live observations (a field
 * missing outside market hours, a history shorter than assumed, a slow call) — a new builder session repairs it.
 */
export function buildRewardRepairPrompt(input: RewardRepairPromptInput): string {
  const { cfg, runtime, commands } = input;
  const rel = liveRelPaths(runtime, cfg.policyDir);
  const iface = input.environmentInterface ?? null;
  const delay = effectiveRewardDelay(input.run, cfg);
  if (input.blind) return buildBlindRewardPrompt(input, input.blind);
  const tasks = [
    `Read \`${rel.reward}\` and reproduce the failure with the recorded observations (the newest lines of \`${rel.observations}\`; the failing ones are listed above) — the reward function receives \`history[t]\` plus up to 64 earlier and exactly ${delay} later step(s), and every observation shape the feed really delivers (including quiet periods, missing or null fields, and a history shorter than assumed).`,
    `Fix \`${rel.reward}\` so it NEVER raises on a real observation: guard every field access, treat an unknown outcome as zero magnitudes for every rule (never a crash), and keep one call well below 1 s. Keep the rule semantics and REWARD_DELAY_STEPS as they are unless the failure proves them wrong.`,
    `Add a test for the failing case to \`${rel.rewardTest}\` and run the reward tests until they pass: \`${commands.rewardTest}\``,
    `Run the dry run until it passes: \`${commands.dryrun}\``,
    'Do not touch policy versions, the feed or git. Finish with a short report: the cause, what you changed, what you deliberately did not change, the test and dry-run results.',
  ];
  return [
    previousAttemptSection(input.previousAttempt),
    'You are repairing the reward function of a LIVE reinforcement run (Somnus AI DevTool Reinforce · Live). Work autonomously — nobody will answer questions. Act with tool calls.',
    `# The reward function fails on live observations\nIt passed its tests and the dry run, but on live data it failed ${input.failures} time${input.failures === 1 ? '' : 's'} in a row, so no step earns a reward and the run cannot learn. Last error:\n${clipText(input.error.trim() || 'unknown error', 2500)}`,
    input.samples.length ? `# Live observations it failed on\n${input.samples.slice(0, 6).map((s) => `- ${compactJson(s, 700)}`).join('\n')}` : '',
    `# Rewards\n${describeRules(cfg.rewardRules)}\nReward delay ${delay} step(s). Reward mode: ${cfg.rewardMode}.`,
    `# Data\n${describeFeed(cfg)}.`,
    environmentSection(input.run),
    environmentInterfaceSection(iface, runtime),
    projectRulesSection(runtime, cfg, iface),
    contractText(runtime, cfg, commands, input.run, iface),
    `# Your tasks\n${tasks.map((t, i) => `${i + 1}. ${t}`).join('\n')}`,
  ]
    .filter(Boolean)
    .join('\n\n');
}

/** §18.4: the reward returns the same total for everything — it cannot see the outcome of a decision. */
function buildBlindRewardPrompt(input: RewardRepairPromptInput, blind: NonNullable<RewardRepairPromptInput['blind']>): string {
  const { cfg, runtime, commands } = input;
  const rel = liveRelPaths(runtime, cfg.policyDir);
  const iface = input.environmentInterface ?? null;
  const delay = effectiveRewardDelay(input.run, cfg);
  const reads = blind.reads.length ? ` It reads ${blind.reads.map((r) => `\`action.${r}\``).join(', ')} — the action never contains an outcome (the policy cannot know it when it acts).` : '';
  const tasks = [
    `Read \`${rel.reward}\` and the newest lines of \`${rel.observations}\`: find where the OUTCOME of a decision shows up in later observations (e.g. a settled round and its winner, a price move, a closed trade in a list the observation carries).`,
    `Rewrite \`${rel.reward}\` so each rule scores the DECISION at \`history[t]\` from the observations: what the policy saw at t (e.g. the price it would pay) and what the later observations show — it must work the same for a version whose orders were never sent (replays and shadow tests). Declare REWARD_DELAY_STEPS so the outcome is inside the history (about ${cfg.episodeSeconds ? `one round = ${Math.ceil(cfg.episodeSeconds / Math.max(0.05, cfg.intervalSeconds))} observations` : 'the time until the outcome is known'} at one observation every ${cfg.intervalSeconds} s).`,
    `Rewrite \`${rel.rewardTest}\` with histories shaped exactly like the recorded observations (copy real lines) — a winning and a losing decision must get different magnitudes — and run it until it passes: \`${commands.rewardTest}\``,
    `Run the dry run: \`${commands.dryrun}\``,
    'Do not touch policy versions, the feed or git. Finish with a short report: where the outcome comes from now, what you changed, the test results.',
  ];
  return [
    previousAttemptSection(input.previousAttempt),
    'You are repairing the reward function of a LIVE reinforcement run (Somnus AI DevTool Reinforce · Live). Work autonomously — nobody will answer questions. Act with tool calls.',
    missionSection(cfg),
    blind.rewarded
      ? `# The reward cannot see outcomes\nThe champion traded ${blind.trades} time${blind.trades === 1 ? '' : 's'} in the last ${blind.rewarded} rewarded steps, yet every step got the same reward (${blind.value ?? 'n/a'}).${reads} With a reward like this every version scores the same, so the run cannot learn anything.`
      : blind.why === 'audit'
        ? `# The reward cannot tell versions apart\nThe reward audit after the last evaluation: ${clipText(blind.note ?? '', 600)}${reads} With a reward like this every version scores the same, and the run cannot learn anything. The rules are fine — the code that measures them is not.`
        : `# The reward cannot see outcomes\nThe run checked the reward code when it started.${reads} With a reward like this every version scores the same (replays and shadow tests send no orders, so nothing ever fills), and the run cannot learn anything.`,
    input.samples.length ? `# Recent live observations\n${input.samples.slice(0, 4).map((s) => `- ${compactJson(s, 1200)}`).join('\n')}` : '',
    `# Rewards\n${describeRules(cfg.rewardRules)}\nReward delay now ${delay} step(s). Reward mode: ${cfg.rewardMode}.`,
    `# Data\n${describeFeed(cfg)}.`,
    environmentSection(input.run),
    environmentInterfaceSection(iface, runtime),
    projectRulesSection(runtime, cfg, iface),
    contractText(runtime, cfg, commands, input.run, iface),
    `# Your tasks\n${tasks.map((t, i) => `${i + 1}. ${t}`).join('\n')}`,
  ]
    .filter(Boolean)
    .join('\n\n');
}

export interface RewardRegeneratePromptInput {
  run: ReinforceRun;
  cfg: LiveConfig;
  runtime: LiveRuntime;
  commands: HarnessCommands;
  /** why the rules changed (the reward audit note / the user's request) */
  reason: string;
  /** the rules before the change (for the diff in the prompt) */
  previousRules: readonly RewardRule[];
  previousAttempt?: PreviousAttempt | null;
  /** §15.1: the environment interface, when the run has one */
  environmentInterface?: EnvironmentInterfaceInfo | null;
}

/**
 * SPEC-PHASE3.md §14.1: the reward rules were revised (reward audit) or replaced — a builder session rewrites
 * reward.* and its tests for the rules in force now, before the versions are re-scored with the new reward.
 */
export function buildRewardRegeneratePrompt(input: RewardRegeneratePromptInput): string {
  const { cfg, runtime, commands } = input;
  const rel = liveRelPaths(runtime, cfg.policyDir);
  const iface = input.environmentInterface ?? null;
  const delay = effectiveRewardDelay(input.run, cfg);
  const tasks = [
    `Rewrite \`${rel.reward}\` for the rules below: one term per rule id (${cfg.rewardRules.map((r) => `\`${r.id}\``).join(', ')}), each computed exactly as its "measured as" definition says, from the observations the feed really delivers (compare with \`${rel.samples}\` and the newest lines of \`${rel.observations}\`). Keep REWARD_DELAY_STEPS unless the new rules need another horizon, and export \`objective_metric(history, t)\` when the objective's outcome is observable (see the harness contract).`,
    `Rewrite \`${rel.rewardTest}\` so every rule gets a non-zero magnitude in at least one test, and run the reward tests until they pass: \`${commands.rewardTest}\``,
    `Run the dry run until it passes: \`${commands.dryrun}\``,
    'Do not touch policy versions, the feed or git. Finish with a short report: what the new reward measures, what you deliberately did not change, and the test / dry-run results.',
  ];
  return [
    previousAttemptSection(input.previousAttempt),
    'You are regenerating the reward function of a LIVE reinforcement run (Somnus AI DevTool Reinforce · Live) because its reward rules changed. Work autonomously — nobody will answer questions. Act with tool calls.',
    missionSection(cfg),
    `# Why the rules changed\n${clipText(input.reason.trim() || 'The reward rules were revised.', 2000)}`,
    `# Objective\n${objectiveLine(cfg.objective)}`,
    `# Rewards now in force\n${describeRules(cfg.rewardRules)}\nReward delay ${delay} step(s). Reward mode: ${cfg.rewardMode}.`,
    input.previousRules.length ? `# Rules before (for reference — no longer used)\n${describeRules(input.previousRules)}` : '',
    `# Data\n${describeFeed(cfg)}.`,
    environmentSection(input.run),
    environmentInterfaceSection(iface, runtime),
    projectRulesSection(runtime, cfg, iface),
    contractText(runtime, cfg, commands, input.run, iface),
    `# Your tasks\n${tasks.map((t, i) => `${i + 1}. ${t}`).join('\n')}`,
  ]
    .filter(Boolean)
    .join('\n\n');
}

export interface PolicyRepairPromptInput {
  run: ReinforceRun;
  cfg: LiveConfig;
  runtime: LiveRuntime;
  commands: HarnessCommands;
  /** the champion version that no longer starts */
  version: number;
  /** the runner's start error (stderr tail included) */
  error: string;
  attempts: number;
  previousAttempt?: PreviousAttempt | null;
  /** §15.1: the environment interface, when the run has one */
  environmentInterface?: EnvironmentInterfaceInfo | null;
}

/**
 * The champion policy no longer loads (a dependency or venv is gone, an edit broke the import, a corrupt state file is
 * read in the constructor) and no other version can take over — a builder session repairs its folder in place so
 * the live loop can start again. What the version trades on must not change.
 */
export function buildPolicyRepairPrompt(input: PolicyRepairPromptInput): string {
  const { cfg, runtime, commands, version } = input;
  const rel = liveRelPaths(runtime, cfg.policyDir);
  const iface = input.environmentInterface ?? null;
  const py = runtime === 'python';
  const tasks = [
    `Reproduce the start failure: load \`${rel.policyEntry(version)}\` the way the harness does (the dry run \`${commands.dryrun}\` targets this version) and read the error.`,
    `Fix the cause without changing what v${version} trades on: restore missing dependencies${py ? ` (install into the workspace venv \`${rel.venv}\`, creating it with \`uv venv ${rel.venv}\` or \`python -m venv ${rel.venv}\` when it is gone)` : ' (npm packages into the project folder)'}, correct broken imports or syntax, and make the constructor tolerate a missing or corrupt state file in its state folder (start from empty state instead of raising). Keep SIGNAL_WEIGHTS / THRESHOLDS and the decision logic as they are.`,
    `Run the dry run until it passes: \`${commands.dryrun}\` (its \`explained\` count must equal the number of decisions).`,
    'Do not touch the reward function, the feed, other versions or git. Finish with a short report: the cause, what you changed, what you deliberately did not change, the dry-run result.',
  ];
  return [
    previousAttemptSection(input.previousAttempt),
    `You are repairing the champion policy of a LIVE reinforcement run (Somnus AI DevTool Reinforce · Live). Work autonomously — nobody will answer questions. Act with tool calls.`,
    missionSection(cfg),
    `# Policy v${version} no longer starts\nThe live loop cannot run because the champion fails to load (${input.attempts} attempt${input.attempts === 1 ? '' : 's'} in a row). Runner error:\n${clipText(input.error.trim() || 'unknown error', 3000)}`,
    `# Objective\n${objectiveLine(cfg.objective)}`,
    `# Data\n${describeFeed(cfg)}.`,
    environmentSection(input.run),
    environmentInterfaceSection(iface, runtime),
    projectRulesSection(runtime, cfg, iface),
    contractText(runtime, cfg, commands, input.run, iface),
    `# Your tasks\n${tasks.map((t, i) => `${i + 1}. ${t}`).join('\n')}`,
  ]
    .filter(Boolean)
    .join('\n\n');
}

export interface NoTradeRepairPromptInput {
  /** §17.4 never trades · §18.2 trades far too often (default 'no_trade') */
  kind?: 'no_trade' | 'overtrading';
  /** overtrading: positions opened within `windowSeconds` */
  tradesInWindow?: number;
  windowSeconds?: number;
  run: ReinforceRun;
  cfg: LiveConfig;
  runtime: LiveRuntime;
  commands: HarnessCommands;
  /** the version to write */
  version: number;
  /** the champion that never traded */
  champion: number;
  decisions: number;
  minutes: number;
  /** "edge_pct: always 0, momentum: always 0" */
  signals: string;
  /** a few distinct reasoning sentences of the champion */
  reasoning: readonly string[];
  /** the newest live observations (full values) */
  observations: readonly unknown[];
  /** `path = value` lines of the newest observation */
  fields: readonly string[];
  championNotes: string;
  environmentInterface?: EnvironmentInterfaceInfo | null;
}

/**
 * SPEC-PHASE3.md §17 — the champion made no trade in a whole window of live decisions. The builder gets the live
 * evidence (what the observations contain, what the champion's signals and reasoning said) and writes a new version
 * that reads the data where it really is. It replaces the champion when it trades on the newest live observations.
 */
export function buildNoTradeRepairPrompt(input: NoTradeRepairPromptInput): string {
  const { cfg, runtime, commands, version, champion } = input;
  const rel = liveRelPaths(runtime, cfg.policyDir);
  const iface = input.environmentInterface ?? null;
  const dir = rel.policyDir(version);
  if (input.kind === 'overtrading') return buildOvertradingRepairPrompt(input);
  const tasks = [
    `Read \`${rel.policyEntry(champion)}\` and find out why it never trades on the observations below: a field it reads that is not in them (or sits deeper, e.g. under a nested object), a value on another scale than its threshold (percent vs fraction), a condition that can never be true, or an order call that fails.`,
    `Create \`${rel.policyEntry(version)}\` in \`${dir}/\` right away with write_file — start from v${champion} and fix the cause. Never modify existing version folders.${cfg.actionMode === 'live' ? ' In live mode the policy executes its decisions through the API itself (see the harness contract).' : ''}`,
    'Keep the strategy idea unless it cannot work on this data. Do not lower thresholds just to force trades — make the signals come from the fields that really exist, on their real scale, so the thresholds mean what they say.',
    `Run the dry run on the newest live observations: \`${commands.dryrun}\`. In its result every signal in \`signalStats\` must take different values, and \`trades\` should be above 0 when the observations call for a trade (orders are never sent in a dry run — \`blockedOrders\` counts attempted ones, and they count as trades).`,
    `Keep \`reasoning\`, \`signals\` and \`traded\` on every act() return and SIGNAL_WEIGHTS / THRESHOLDS at the top of the policy file.`,
    `Write \`${rel.notes(version)}\`: first line \`# Approach: <short name>\`, then why v${champion} never traded and what you changed, and at the end the \`\`\`signals block.`,
    'Stop every process you started. Do not commit, reset or switch git branches.',
    'Finish with a short report: the cause, what you changed, what you deliberately did not change, and the dry-run result (trades, signalStats).',
  ];
  return [
    `You are repairing the policy of a LIVE reinforcement run (Somnus AI DevTool Reinforce · Live). Work autonomously — nobody will answer questions. Build policy version ${version}.`,
    missionSection(cfg),
    `# Champion v${champion} never trades\nIt made no trade in ${input.decisions} live decisions (about ${input.minutes} min). Every reward is therefore the same, so the run cannot learn anything until a version trades.\nIts signals over that time: ${input.signals || '(it reported none)'}.${
      input.reasoning.length ? `\nIts reasoning: ${input.reasoning.map((r) => `"${clipText(r, 200)}"`).join(' · ')}` : ''
    }`,
    `# Objective\n${objectiveLine(cfg.objective, 3000)}`,
    input.fields.length
      ? `# Fields of the newest live observation (nested paths; arrays show their first element)\n${input.fields.map((l) => `- ${l}`).join('\n')}`
      : '',
    input.observations.length
      ? `# Newest live observations\n${input.observations.map((o) => `- ${compactJson(o, 1500)}`).join('\n')}`
      : '',
    `# Rewards\n${describeRules(cfg.rewardRules)}\nReward code: \`${rel.reward}\`.`,
    input.championNotes.trim() ? `# Champion v${champion} notes\n${clipText(input.championNotes.trim(), 3000)}` : '',
    environmentSection(input.run),
    environmentInterfaceSection(iface, runtime),
    projectRulesSection(runtime, cfg, iface),
    contractText(runtime, cfg, commands, input.run, iface),
    `# Signal summary (what the policy believes matters)\n${signalSummaryRequirement(rel.notes(version))}`,
    `# Your tasks\n${tasks.map((t, i) => `${i + 1}. ${t}`).join('\n')}`,
  ]
    .filter(Boolean)
    .join('\n\n');
}

/** §18.2: the champion opens far more positions than the mission allows — it has no position discipline. */
function buildOvertradingRepairPrompt(input: NoTradeRepairPromptInput): string {
  const { cfg, runtime, commands, version, champion } = input;
  const rel = liveRelPaths(runtime, cfg.policyDir);
  const iface = input.environmentInterface ?? null;
  const dir = rel.policyDir(version);
  const limits = missionLimitsLine(cfg);
  const tasks = [
    `Read \`${rel.policyEntry(champion)}\` and find out why it enters again and again: no record of the round / position it already opened, a condition that is true on almost every observation (a threshold on the wrong scale), or no check of what it holds and of the available cash.`,
    `Create \`${rel.policyEntry(version)}\` in \`${dir}/\` right away with write_file — start from v${champion}, keep its idea, and add the position discipline of the harness contract${limits ? ` (${limits})` : ''}: remember the round you entered (set it when you DECIDE, also outside live mode), hold for the rest of that round, check cash and pending orders before an order. Never modify existing version folders.`,
    'Move the entry rules into named presets in params.json (entry window, thresholds on their real scale, max price, stake) so later cycles tune values instead of code.',
    `Run the dry run on the newest live observations: \`${commands.dryrun}\` — \`trades\` must stay within the mission's limit for the time those observations cover, and every signal in \`signalStats\` must take different values.`,
    `Write \`${rel.notes(version)}\`: first line \`# Approach: <short name>\`, then why v${champion} over-traded and what you changed, and at the end the \`\`\`signals block.`,
    'Stop every process you started. Do not commit, reset or switch git branches.',
    'Finish with a short report: the cause, what you changed, what you deliberately did not change, and the dry-run result (trades, signalStats).',
  ];
  return [
    `You are repairing the policy of a LIVE reinforcement run (Somnus AI DevTool Reinforce · Live). Work autonomously — nobody will answer questions. Build policy version ${version}.`,
    missionSection(cfg),
    `# Champion v${champion} trades far too often\nIt opened ${input.tradesInWindow ?? input.decisions} positions in the last ${input.windowSeconds ?? '?'} s${limits ? ` — the mission allows ${limits}` : ''}. Every extra entry pays the spread and drains the paper budget, and a policy that buys on every observation cannot learn when to buy.${
      input.reasoning.length ? `\nIts reasoning: ${input.reasoning.map((r) => `"${clipText(r, 200)}"`).join(' · ')}` : ''
    }${input.signals ? `\nIts signals: ${input.signals}.` : ''}`,
    `# Objective\n${objectiveLine(cfg.objective, 3000)}`,
    input.fields.length ? `# Fields of the newest live observation (nested paths; arrays show their first element)\n${input.fields.map((l) => `- ${l}`).join('\n')}` : '',
    input.observations.length ? `# Newest live observations\n${input.observations.map((o) => `- ${compactJson(o, 1500)}`).join('\n')}` : '',
    `# Rewards\n${describeRules(cfg.rewardRules)}\nReward code: \`${rel.reward}\`.`,
    input.championNotes.trim() ? `# Champion v${champion} notes\n${clipText(input.championNotes.trim(), 3000)}` : '',
    environmentSection(input.run),
    environmentInterfaceSection(iface, runtime),
    projectRulesSection(runtime, cfg, iface),
    contractText(runtime, cfg, commands, input.run, iface),
    `# Signal summary (what the policy believes matters)\n${signalSummaryRequirement(rel.notes(version))}`,
    `# Your tasks\n${tasks.map((t, i) => `${i + 1}. ${t}`).join('\n')}`,
  ]
    .filter(Boolean)
    .join('\n\n');
}

/** Ready-to-run harness command lines for the agent (rendered for the user's shell). */
export interface HarnessCommands {
  rewardTest: string;
  dryrun: string;
  /** replay of a version folder on the train split (or the whole log during setup) */
  replay(version: number): string;
  interpreter: string;
  /** §15.1: runs the builder's env_smoke file (null when the run has no environment interface stage) */
  envSmoke?: string | null;
  /** §21.2: measures the evidence through the history adapter (null when the run has neither history nor observations) */
  evidence?: string | null;
  /** §21.6: replays a version folder on the holdout rounds of the history (null when the adapter has no synthetic_observation) */
  historyReplay?: ((version: number) => string) | null;
}

// ───────────────────────────── environment interface (§15.1) ─────────────────────────────

/** The environment interface built in setup stage 0, as later prompts carry it instead of the full docs. */
export interface EnvironmentInterfaceInfo {
  /** workspace-relative paths */
  clientPath: string;
  smokePath: string;
  notesPath: string;
  /** ENVIRONMENT.md text */
  notes: string;
  /** function signatures of env_client (see {@link parseClientSignatures}) */
  signatures: string[];
  /** LOCALCLAUDE_ENV_URL the engine sets, or null */
  envUrl: string | null;
  /** last smoke result (null = not run yet) */
  smokeOk: boolean | null;
  smokeDetail?: string | null;
}

const MAX_NOTES_CHARS = 3000;
const MAX_SIGNATURES = 40;

/**
 * Function signatures of an env_client module: Python `def name(params)` lines and Node `export function name(params)`
 * / `export const name = (params) =>` lines, private (`_`-prefixed) helpers left out. Used in the later prompts and to
 * count reads / actions for the thread event.
 */
export function parseClientSignatures(source: string, runtime: LiveRuntime): string[] {
  const out: string[] = [];
  const seen = new Set<string>();
  const push = (name: string, params: string, prefix: string) => {
    if (!name || name.startsWith('_') || seen.has(name)) return;
    seen.add(name);
    const p = params.replace(/\s+/g, ' ').trim();
    out.push(`${prefix}${name}(${p})`);
  };
  for (const raw of source.split(/\r?\n/)) {
    const line = raw.trimEnd();
    if (runtime === 'python') {
      const m = /^(?:async\s+)?def\s+([A-Za-z_]\w*)\s*\(([^)]*)\)/.exec(line);
      if (m) push(m[1], m[2], 'def ');
      continue;
    }
    const fn = /^export\s+(?:async\s+)?function\s*\*?\s*([A-Za-z_$][\w$]*)\s*\(([^)]*)\)/.exec(line);
    if (fn) {
      push(fn[1], fn[2], '');
      continue;
    }
    const arrow = /^export\s+const\s+([A-Za-z_$][\w$]*)\s*=\s*(?:async\s+)?\(([^)]*)\)\s*=>/.exec(line);
    if (arrow) push(arrow[1], arrow[2], '');
  }
  return out.slice(0, MAX_SIGNATURES);
}

const ACTION_NAME = /^(?:buy|sell|place|order|cancel|close|open|submit|send|set|post|put|delete|remove|execute|exec|trade|act|reset|withdraw|deposit|transfer|create|update|write|move|start|stop)(?![a-z]*s$)/i;
/** plural nouns that start with an action verb but list things: trades(), orders(), settings() … */
const LIST_NAME = /^(?:get_?)?(?:trades|orders|positions|fills|settings|states|stats|closes|opens|sets|starts|stops|moves|posts|puts|updates|writes|acts|actions|events|transfers|deposits|withdrawals|orderbooks?|books)$/i;
const ACTION_PARAM = /^(?:side|amount|amount_usd|amountusd|qty|quantity|shares|size|price|stake|notional|direction)$/i;
const HELPER_NAME = /^(?:source_tag|sourcetag|base_url|baseurl|main|request|get|post|call|http|fetch|url|headers|log)$/i;

/**
 * Reads vs actions of an env_client, by name and parameters: a `source` parameter or an order-like parameter (side,
 * amount, shares …) makes an action, as does an order-like verb (`buy`, `cancel`, `reset` …) unless the name is a
 * plural listing (`trades()`, `orders()`); helpers (`SOURCE_TAG`, `_get`) are left out.
 */
export function classifyClientFunctions(signatures: readonly string[]): { reads: string[]; actions: string[] } {
  const reads: string[] = [];
  const actions: string[] = [];
  for (const sig of signatures) {
    const m = /^(?:def\s+)?([A-Za-z_$][\w$]*)\s*\(([^)]*)\)/.exec(sig);
    if (!m) continue;
    const name = m[1];
    if (HELPER_NAME.test(name) || /^SOURCE_TAG$/i.test(name)) continue;
    const params = m[2]
      .split(',')
      .map((p) => p.trim().replace(/^\*+/, '').split(/[=:\s{]/)[0])
      .filter(Boolean);
    const byParams = params.includes('source') || params.some((p) => ACTION_PARAM.test(p));
    const byName = ACTION_NAME.test(name) && !LIST_NAME.test(name);
    if (byParams || byName) actions.push(name);
    else reads.push(name);
  }
  return { reads, actions };
}

/** "Environment interface ready: 4 reads, 2 actions, smoke OK" — the thread event of stage 0. */
export function environmentInterfaceSummary(signatures: readonly string[], smokeOk: boolean, smokeDetail = ''): string {
  const { reads, actions } = classifyClientFunctions(signatures);
  const reads_ = `${reads.length} read${reads.length === 1 ? '' : 's'}`;
  const actions_ = `${actions.length} action${actions.length === 1 ? '' : 's'}`;
  return `Environment interface ${smokeOk ? 'ready' : 'built'}: ${reads_}${reads.length ? ` (${reads.join(', ')})` : ''}, ${actions_}${actions.length ? ` (${actions.join(', ')})` : ''}, smoke ${smokeOk ? 'OK' : `FAILED${smokeDetail ? ` — ${clipText(smokeDetail, 300)}` : ''}`}`;
}

/** How a policy / the feed adapter imports env_client (per runtime), as prompt lines. */
function envClientImportLines(runtime: LiveRuntime, clientPath: string): string {
  const py = runtime === 'python';
  return py
    ? [
        '```python',
        '# in a policy (any version folder) — env_client.py lives in the live folder, which the harness passes as LOCALCLAUDE_LIVE_DIR:',
        'import os, sys',
        'sys.path.insert(0, os.environ["LOCALCLAUDE_LIVE_DIR"])',
        'import env_client',
        '# in the feed adapter (same folder as env_client.py): plain `import env_client`',
        '```',
      ].join('\n')
    : [
        '```js',
        '// in a policy (any version folder) — env_client.mjs lives in the live folder, which the harness passes as LOCALCLAUDE_LIVE_DIR:',
        "import path from 'node:path';",
        "import { pathToFileURL } from 'node:url';",
        `const env_client = await import(pathToFileURL(path.join(process.env.LOCALCLAUDE_LIVE_DIR, 'env_client.mjs')).href);`,
        `// in the feed adapter (same folder): import * as env_client from './env_client.mjs';`,
        '```',
      ].join('\n');
}

/**
 * §15.1: what later builder prompts carry INSTEAD of the full README / docs — the environment notes and the client's
 * signatures. Empty when the run has no interface (older runs, or nothing to interface with).
 */
export function environmentInterfaceSection(info: EnvironmentInterfaceInfo | null | undefined, runtime: LiveRuntime): string {
  if (!info) return '';
  const { reads, actions } = classifyClientFunctions(info.signatures);
  const smoke = info.smokeOk === null ? 'not run yet' : info.smokeOk ? 'OK' : `FAILED${info.smokeDetail ? ` (${clipText(info.smokeDetail, 300)})` : ''}`;
  const lines = [
    '# Environment interface (built in setup — use it, do not rewrite it)',
    `\`${info.clientPath}\` is the ONLY way policies and the feed talk to the environment: reads ${reads.length ? reads.map((r) => `\`${r}()\``).join(', ') : '(none)'}; actions ${actions.length ? actions.map((a) => `\`${a}()\``).join(', ') : '(none)'}. Its base URL comes from LOCALCLAUDE_ENV_URL${info.envUrl ? ` (currently ${info.envUrl})` : ''} and \`SOURCE_TAG()\` returns LOCALCLAUDE_SOURCE_TAG. Smoke check \`${info.smokePath}\`: ${smoke}.`,
    'Signatures:',
    '```',
    ...(info.signatures.length ? info.signatures : ['(no functions found — read the file)']),
    '```',
    envClientImportLines(runtime, info.clientPath),
    `You may ADD read functions to \`${info.clientPath}\` when you need more data (keep every existing signature unchanged — other versions depend on them; the run re-runs the smoke after any change). Never call the HTTP API directly from a policy.`,
    `## Environment notes (\`${info.notesPath}\`, written from the docs)`,
    info.notes.trim() ? clipText(info.notes.trim(), MAX_NOTES_CHARS) : '(empty — read the file and the docs)',
    'The project docs (README*, docs/*, the API help endpoint, the MCP server source) stay readable with read_file when the notes are not enough.',
  ];
  return lines.join('\n');
}

/** §15.2: the honesty rules every builder prompt carries (the run checks the numbers). */
function integrityLines(runtime: LiveRuntime, cfg: LiveConfig): string[] {
  const rel = liveRelPaths(runtime, cfg.policyDir);
  return [
    '## Honesty rules (the run checks the numbers)',
    `- NEVER lower a threshold, edit \`${rel.samples}\` (the run keeps its own copy and restores it) or change a test just to make a check pass — fix the cause, or say in your report why the check is wrong. A "demo" signal faked into the samples is a broken setup, not a passing one.`,
    `- \`${rel.rewardTest}\` and \`${rel.envSmoke}\` are YOUR files: when you change the design deliberately (e.g. how holds are scored), update the tests to the new design; never silently revert a design to make an old test pass.`,
    '- Your FINAL report lists what you changed AND what you deliberately did not do (with the reason). The run appends the measured figures (reward tests passed / failed, dry run scored N of M, distinct reward totals, hold-reward distribution, trades) under your report, so every claim is checked against numbers.',
  ];
}

export interface EnvironmentInterfacePromptInput {
  run: ReinforceRun;
  cfg: LiveConfig;
  runtime: LiveRuntime;
  /** rendered command that runs env_smoke (null when unknown) */
  smokeCommand: string | null;
  /** LOCALCLAUDE_ENV_URL the engine will set (null when it has none — the client must use the documented default) */
  envUrl: string | null;
  samples: unknown[];
  /** the files already exist (a retried setup / a failed smoke): fix instead of rewrite */
  existing: { client: boolean; smoke: boolean; notes: boolean };
  /** why the last smoke failed, if it ran */
  smokeProblem?: string | null;
  previousAttempt?: PreviousAttempt | null;
}

/**
 * SPEC-PHASE3.md §15.1 — setup stage 0: build the environment interface (client module, read-only smoke checks,
 * ENVIRONMENT.md notes) from the docs, the API and any MCP server source, before the feed / reward / policy work.
 */
export function buildEnvironmentInterfacePrompt(input: EnvironmentInterfacePromptInput): string {
  const { cfg, runtime } = input;
  const rel = liveRelPaths(runtime, cfg.policyDir);
  const py = runtime === 'python';
  const url = input.envUrl ?? 'http://127.0.0.1:PORT';
  const clientExample = py
    ? [
        '```python',
        '# .localclaude/live/env_client.py — the ONE place that talks to the environment (stdlib only)',
        'import json, os, urllib.request, urllib.error',
        '',
        `BASE_URL = os.environ.get("LOCALCLAUDE_ENV_URL", "${url}").rstrip("/")   # documented default when the run sets none`,
        '',
        'def SOURCE_TAG():',
        '    """The tag every action must carry (the running policy version), e.g. "rl-v3"."""',
        '    return os.environ.get("LOCALCLAUDE_SOURCE_TAG", "rl")',
        '',
        'def _get(path, timeout=5):',
        '    with urllib.request.urlopen(BASE_URL + path, timeout=timeout) as r:',
        '        return json.load(r)',
        '',
        'def _post(path, body, timeout=10):',
        '    req = urllib.request.Request(BASE_URL + path, data=json.dumps(body).encode("utf-8"), method="POST",',
        '                                 headers={"content-type": "application/json"})',
        '    try:',
        '        with urllib.request.urlopen(req, timeout=timeout) as r:',
        '            return json.load(r)',
        '    except urllib.error.HTTPError as e:            # 4xx with a JSON body = a clear rejection, not a crash',
        '        try:',
        '            return json.load(e)',
        '        except ValueError:',
        '            return {"ok": False, "error": f"HTTP {e.code}"}',
        '',
        '# ── reads (one function per endpoint the docs list) ──',
        'def state():',
        '    """Full environment state — the observation the feed adapter forwards (adapt the path)."""',
        '    return _get("/api/state")',
        '',
        'def positions():',
        '    return _get("/api/positions")',
        '',
        '# ── actions (one per documented action; the MCP tool definitions tell you the semantics) ──',
        'def buy(side, amount, source=None):',
        '    """Returns the parsed JSON response; {"ok": False, "error": ...} when the order was rejected."""',
        '    return _post("/api/buy", {"side": side, "amount": amount, "source": source or SOURCE_TAG()})',
        '',
        'def sell(side=None, position_id=None, shares=None, source=None):',
        '    body = {"source": source or SOURCE_TAG()}',
        '    if position_id: body.update({"positionId": position_id, "shares": shares})',
        '    else: body["side"] = side',
        '    return _post("/api/sell", body)',
        '```',
      ].join('\n')
    : [
        '```js',
        '// .localclaude/live/env_client.mjs — the ONE place that talks to the environment (no dependencies)',
        `export const BASE_URL = (process.env.LOCALCLAUDE_ENV_URL || '${url}').replace(/\\/$/, ''); // documented default when the run sets none`,
        '',
        '/** The tag every action must carry (the running policy version), e.g. "rl-v3". */',
        "export function SOURCE_TAG() { return process.env.LOCALCLAUDE_SOURCE_TAG || 'rl'; }",
        '',
        'async function get(path, timeoutMs = 5000) {',
        '  const res = await fetch(BASE_URL + path, { signal: AbortSignal.timeout(timeoutMs) });',
        '  if (!res.ok) throw new Error(`GET ${path}: HTTP ${res.status}`);',
        '  return res.json();',
        '}',
        '',
        'async function post(path, body, timeoutMs = 10000) {',
        "  const res = await fetch(BASE_URL + path, { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify(body), signal: AbortSignal.timeout(timeoutMs) });",
        '  try { return await res.json(); }                       // 4xx with a JSON body = a clear rejection, not a crash',
        '  catch { return { ok: false, error: `HTTP ${res.status}` }; }',
        '}',
        '',
        '// ── reads (one function per endpoint the docs list) ──',
        '/** Full environment state — the observation the feed adapter forwards (adapt the path). */',
        "export function state() { return get('/api/state'); }",
        "export function positions() { return get('/api/positions'); }",
        '',
        '// ── actions (one per documented action; the MCP tool definitions tell you the semantics) ──',
        '/** Returns the parsed JSON response; { ok: false, error } when the order was rejected. */',
        "export function buy(side, amount, source) { return post('/api/buy', { side, amount, source: source || SOURCE_TAG() }); }",
        'export function sell({ side, positionId, shares, source } = {}) {',
        "  return post('/api/sell', positionId ? { positionId, shares, source: source || SOURCE_TAG() } : { side, source: source || SOURCE_TAG() });",
        '}',
        '```',
      ].join('\n');
  const smokeExample = py
    ? [
        '```python',
        '# .localclaude/live/env_smoke.py — READ-ONLY checks; never places an order or changes state',
        'import json, sys',
        'import env_client',
        '',
        'checks = []',
        'def check(name, fn):',
        '    try:',
        '        detail = fn()',
        '        checks.append({"name": name, "ok": True, "detail": str(detail)[:200]})',
        '    except Exception as exc:',
        '        checks.append({"name": name, "ok": False, "detail": f"{type(exc).__name__}: {exc}"[:300]})',
        '',
        'def field(obj, path):',
        '    for key in path.split("."):',
        '        obj = obj[key]                       # KeyError = the field the feed needs is missing',
        '    return obj',
        '',
        's = None',
        'def read_state():',
        '    global s',
        '    s = env_client.state()',
        '    return f"{len(s)} top-level keys"',
        'check("state()", read_state)',
        'check("state has the feed fields", lambda: [field(s, p) for p in ["tick.btc_chg_pct", "account.cash"]])   # the nested paths the feed will use',
        'check("positions()", lambda: len(env_client.positions()))',
        '# an action endpoint: only a documented validation-only call (e.g. an invalid amount that must be rejected) — else skip it as "untested"',
        'check("buy() answers (validation only)", lambda: env_client.buy("Up", 0).get("error") or (_ for _ in ()).throw(AssertionError("amount 0 was not rejected")))',
        'checks.append({"name": "sell()", "ok": True, "detail": "untested — no validation-only call documented"})',
        '',
        'ok = all(c["ok"] for c in checks)',
        'print(json.dumps({"type": "result", "ok": ok, "checks": checks}))',
        'sys.exit(0 if ok else 1)',
        '```',
      ].join('\n')
    : [
        '```js',
        '// .localclaude/live/env_smoke.mjs — READ-ONLY checks; never places an order or changes state',
        "import * as env_client from './env_client.mjs';",
        '',
        'const checks = [];',
        'async function check(name, fn) {',
        '  try { checks.push({ name, ok: true, detail: String(await fn()).slice(0, 200) }); }',
        '  catch (err) { checks.push({ name, ok: false, detail: String(err && err.message || err).slice(0, 300) }); }',
        '}',
        'function field(obj, path) {',
        "  for (const key of path.split('.')) { if (obj == null || !(key in obj)) throw new Error(`missing field ${path}`); obj = obj[key]; }",
        '  return obj;',
        '}',
        '',
        'let s;',
        "await check('state()', async () => { s = await env_client.state(); return `${Object.keys(s).length} top-level keys`; });",
        "await check('state has the feed fields', () => ['tick.btc_chg_pct', 'account.cash'].map((p) => field(s, p))); // the nested paths the feed will use",
        "await check('positions()', async () => (await env_client.positions()).length);",
        '// an action endpoint: only a documented validation-only call (e.g. an invalid amount that must be rejected) — else skip it as "untested"',
        "await check('buy() answers (validation only)', async () => { const r = await env_client.buy('Up', 0); if (!r.error) throw new Error('amount 0 was not rejected'); return r.error; });",
        "checks.push({ name: 'sell()', ok: true, detail: 'untested — no validation-only call documented' });",
        '',
        'const ok = checks.every((c) => c.ok);',
        "console.log(JSON.stringify({ type: 'result', ok, checks }));",
        'process.exit(ok ? 0 : 1);',
        '```',
      ].join('\n');
  const existing: string[] = [];
  if (input.existing.client) existing.push(`\`${rel.envClient}\` exists — read it and fix / extend it instead of starting over.`);
  if (input.existing.smoke) existing.push(`\`${rel.envSmoke}\` exists — fix it.`);
  if (input.existing.notes) existing.push(`\`${rel.envNotes}\` exists — update it.`);
  const tasks = [
    `Read the environment's documentation and code: README*, docs/*, the API help endpoint if one exists (e.g. \`GET ${url}/api\` or \`/api/docs\` with http_request), \`.mcp.json\` and any \`mcp-server.*\` file — the MCP tool definitions (names, arguments, descriptions) tell you the exact action semantics. If tools named \`<server>__<tool>\` are available to you in this session (e.g. \`weather_api__get_forecast\`), call the read-only ones (state / positions / trades) to learn the real field names and action semantics before writing env_client — never the ones that place orders. The runtime policy still uses HTTP through env_client because policies run as separate processes; the MCP server source shows which HTTP calls each tool makes.`,
    `Write \`${rel.envClient}\`: one small module with READ functions (\`state()\` first, then whatever the docs expose: positions, trades, ticks, …) and ACTION functions (\`buy(side, amount, source)\`, \`sell(...)\`, … — one per documented action) that return parsed JSON and raise / return clear errors. When the API documents a way to reset the paper account (e.g. \`POST /api/reset\`), add \`reset(cash${runtime === 'python' ? '=None' : ''})\` too — the run calls it to give every policy version the same starting budget (policies never call it). Base URL from LOCALCLAUDE_ENV_URL with the documented default; a \`SOURCE_TAG()\` helper reading LOCALCLAUDE_SOURCE_TAG. No other file may talk to the API directly.`,
    `Write \`${rel.envSmoke}\`: read-only live checks against the running environment — every read function returns without error; the fields the feed will use exist (list their nested paths); each action endpoint answers a validation-only call when the API documents one (else skip it and report it as "untested"). It must NEVER place an order or change state. Print exactly one line \`{"type":"result","ok":bool,"checks":[{"name","ok","detail"}]}\` at the end and exit 0 when ok.`,
    `Write \`${rel.envNotes}\` (at most 2 KB, plain Markdown): how this environment works — the observation fields with nested paths and units; the actions with their constraints (minimum sizes, timing windows, fill delays); how outcomes / rewards become observable and after how long; pitfalls from the docs. Later builder sessions get THIS file instead of the docs, so write what a policy author needs.`,
    `Run the smoke${input.smokeCommand ? `: \`${input.smokeCommand}\`` : ''} until it prints \`"ok": true\`. Fix the client (or the notes) when a check fails; do not weaken a check to make it pass.`,
    'Stop every process you started. Do not start, stop or restart the environment. Do not commit or switch git branches.',
    'Finish with a short report: the read and action functions you wrote, the smoke result, and what you deliberately left out (e.g. actions without a validation-only call).',
  ];
  return [
    previousAttemptSection(input.previousAttempt),
    'You are preparing a LIVE reinforcement run (Somnus AI DevTool Reinforce · Live) in this project folder. Before any policy is written, the run needs an INTERFACE to its environment: a client module, a read-only smoke check and notes — built by you from the docs, so that every later step uses one tested way to read data and send actions. Work autonomously — nobody will answer questions. Act with tool calls: create the files early with write_file and improve them afterwards — this stage fails if they are missing when you stop.',
    `# Objective of the run\n${objectiveLine(cfg.objective, 3000)}`,
    `# Data\n${describeFeed(cfg)}.${input.envUrl ? ` The environment's HTTP API is at ${input.envUrl} (the run sets LOCALCLAUDE_ENV_URL to it for every script it starts).` : ' The run sets no LOCALCLAUDE_ENV_URL — find the API base URL in the docs and use it as the default.'}`,
    input.samples.length
      ? `# Sample observations (as delivered by the feed)\n${input.samples.slice(0, 5).map((s) => `- ${compactJson(s, 600)}`).join('\n')}\nThey were saved to \`${rel.samples}\` — the smoke must check that the fields the feed uses exist in what \`state()\` returns.`
      : '',
    input.smokeProblem ? `# The last smoke run failed\n${clipText(input.smokeProblem, 1500)}\nFix the cause (a wrong path, a missing field, an endpoint that needs another body) — never weaken the check.` : '',
    environmentSection(input.run),
    existing.length ? `# Existing files\n${existing.map((e) => `- ${e}`).join('\n')}` : '',
    `# What the client looks like (copy the shape — adapt paths, bodies and field names to what the docs really say)\n${clientExample}`,
    `# What the smoke looks like (copy the shape — read-only; list the real nested paths the feed needs)\n${smokeExample}`,
    `# Interpreter\n${py ? 'Python — stdlib only (urllib, json), so the client works in every version folder without installs.' : 'Node.js — built-in fetch only, no npm packages.'} Run scripts with run_command from the project folder.`,
    integrityLines(runtime, cfg).join('\n'),
    `# Your tasks\n${tasks.map((t, i) => `${i + 1}. ${t}`).join('\n')}`,
  ]
    .filter(Boolean)
    .join('\n\n');
}

export function envClientInterfaceSummary(runtime: LiveRuntime): string {
  return runtime === 'python'
    ? 'read functions such as `def state()` and action functions such as `def buy(side, amount, source=None)` calling the environment HTTP API (base URL from LOCALCLAUDE_ENV_URL) plus `def SOURCE_TAG()`'
    : 'exported read functions such as `state()` and action functions such as `buy(side, amount, source)` calling the environment HTTP API (base URL from LOCALCLAUDE_ENV_URL) plus `SOURCE_TAG()`';
}

export function envSmokeInterfaceSummary(): string {
  return 'read-only checks of every env_client read function and the feed fields that print `{"type":"result","ok":bool,"checks":[{name, ok, detail}]}`';
}

export function envNotesInterfaceSummary(): string {
  return 'at most 2 KB of notes: observation fields with nested paths and units, actions with constraints, how and when outcomes become observable, pitfalls';
}

/** Follow-up message in the same builder session when the smoke check failed (§15.1). */
export function buildSmokeFailedNudge(detail: string, smokePath: string, clientPath: string, smokeCommand: string | null): string {
  return `The environment smoke check failed: ${clipText(detail.trim() || 'it printed no result', 1500)}. Fix the cause in \`${clientPath}\` (or the check in \`${smokePath}\` when it reads the wrong path) — do not weaken or remove the check — then run it again${smokeCommand ? ` (\`${smokeCommand}\`)` : ''} until it prints "ok": true, and report what was wrong.`;
}

export function clipText(text: string, max: number): string {
  if (text.length <= max) return text;
  const head = Math.floor(max * 0.7);
  return `${text.slice(0, head)}\n… (${text.length - max} characters omitted) …\n${text.slice(text.length - (max - head))}`;
}

export function compactJson(value: unknown, max = 400): string {
  let text: string;
  try {
    text = typeof value === 'string' ? value : (JSON.stringify(value) ?? 'null');
  } catch {
    text = String(value);
  }
  return text.length > max ? `${text.slice(0, max - 1)}…` : text;
}

export function describeFeed(cfg: LiveConfig): string {
  const f = cfg.feed;
  switch (f.kind) {
    case 'stream_command':
      return `A program that prints one JSON observation per line: \`${f.command}\``;
    case 'poll_command':
      return `A command run every ${cfg.intervalSeconds} s whose output is one JSON observation: \`${f.command}\``;
    case 'http':
      return `${f.method} ${f.url} every ${cfg.intervalSeconds} s (JSON${f.jsonPath ? `, field "${f.jsonPath}"` : ''})`;
    case 'file':
      return `New ${f.format.toUpperCase()} rows appended to ${f.path}`;
    case 'replay':
      return `Recorded data replayed from ${f.path} (${f.format.toUpperCase()}, ${f.speed > 0 ? `${f.speed} observations/s` : 'as fast as possible'})`;
    default:
      return `Built by you from this description: ${f.description}`;
  }
}

/** One line per rule; §14.1: a rule's `definition` (how it is measured) follows so the reward code measures the right thing. */
export function describeRules(rules: readonly RewardRule[]): string {
  return rules
    .map(
      (r) =>
        `- \`${r.id}\` (${r.sign === '+' ? '+ reward' : '− penalty'}, weight ${r.weight}): ${r.description}${
          r.definition?.trim() ? `\n  measured as: ${clipText(r.definition.trim(), 600)}` : ''
        }`,
    )
    .join('\n');
}

/** §14.1: the reward module's optional objective_metric() so the run can audit reward vs. objective. */
function objectiveMetricLines(runtime: LiveRuntime, cfg: LiveConfig): string[] {
  const py = runtime === 'python';
  const declaration = py ? '`def objective_metric(history, t)`' : '`export function objective_metric(history, t)`';
  return [
    `- OBJECTIVE METRIC: when the objective's own outcome is observable in the data (an equity / balance delta, a settled trade's PnL, an error count …), also export ${declaration} in the reward module returning that number for the scored step (positive = the objective got better, negative = worse; ${py ? 'None' : 'null'} when unknown), computed from the observations only — never from the rules. The run compares it with the reward after every evaluation to notice a reward that stopped measuring "${clipText(cfg.objective.replace(/\s+/g, ' '), 80)}".`,
  ];
}

/** §14.2: builders declare build steps and keep tunables in params.json — the engine restarts processes for them. */
function rebuildLines(runtime: LiveRuntime, cfg: LiveConfig, run: ReinforceRun | null): string[] {
  const py = runtime === 'python';
  const rel = liveRelPaths(runtime, cfg.policyDir);
  const envHint = run?.config.environment?.length
    ? `- ENVIRONMENT PROCESSES ARE RESTARTED FOR YOU: after this session the engine restarts every managed process whose code changed (running its build step first). A process that needs a build before it picks up code changes must declare it in \`.localclaude/environment.json\`: \`{ "<processId>": { "buildCommand": "npm run build", "hotReload": false } }\` (\`hotReload: true\` = it reloads changed code itself and must never be restarted). If the code is not built for that, a JSON the process reads at startup is enough. Process ids: ${run.config.environment.map((s) => `\`${s.id}\``).join(', ')}.`
    : '';
  return [
    ...(envHint ? [envHint] : []),
    `- TUNABLES IN JSON, NOT CODE: keep thresholds, sizes and weights in \`${rel.policyDir(1).replace(/v1$/, 'v<N>')}/params.json\` (the defaults stay in SIGNAL_WEIGHTS / THRESHOLDS). The harness passes its path as LOCALCLAUDE_PARAMS_PATH, hands the parsed object to the policy (${py ? '`Policy(state_dir, params=...)` when the constructor accepts `params`, and always as `self.params`' : '`createPolicy(stateDir, params)` and as `policy.params`'}) and re-reads the file every 10 s while the policy runs — a changed file updates \`params\` and calls ${py ? '`on_params(params)`' : '`onParams(params)`'} when defined — so tuning never needs a rebuild or a new version. Environment programs should do the same with a params.json read at startup.`,
  ];
}

function policyKindText(cfg: LiveConfig): string {
  switch (cfg.policyKind) {
    case 'code':
      return 'The policy must be a hand-written program (heuristics, rules, statistics, feature engineering) — no trained ML model and no LLM calls.';
    case 'ml':
      return 'The policy must be a learned model (e.g. online learning, gradient boosting or a small neural net trained on the recorded observations, or tabular / contextual-bandit / Q-learning over replayed experience).';
    case 'llm':
      return `The policy must decide by calling the Ollama model \`${cfg.policyModel ?? ''}\` (URL in the environment variable LOCALCLAUDE_OLLAMA_URL, model in LOCALCLAUDE_POLICY_MODEL) with a strict per-step timeout well below ${cfg.decisionTimeoutSeconds} s and a safe fallback action when the call fails.`;
    default:
      return 'Choose the approach that will earn the most reward: heuristics, feature engineering, a model trained on the recorded observations, or reinforcement learning over replayed experience.';
  }
}

/** Origin of the first managed environment process with a readyUrl, e.g. "http://127.0.0.1:8787". */
function environmentOrigin(run: ReinforceRun | null): string | null {
  for (const spec of run?.config.environment ?? []) {
    if (!spec.readyUrl) continue;
    try {
      return new URL(spec.readyUrl).origin;
    } catch {
      /* not a URL */
    }
  }
  return null;
}

/** §15.1: the live-mode order example when the run has an env_client — the policy calls it instead of the raw API. */
function envClientOrderExample(runtime: LiveRuntime, iface: EnvironmentInterfaceInfo): string {
  const py = runtime === 'python';
  const { actions } = classifyClientFunctions(iface.signatures);
  const buy = actions.find((a) => /^buy/i.test(a)) ?? actions[0] ?? 'buy';
  const sig = iface.signatures.find((s) => new RegExp(`^(?:def\\s+)?${buy}\\(`).test(s)) ?? `${buy}(side, amount, source)`;
  return py
    ? [
        '```python',
        '# Inside act(), when the policy decides to trade and LOCALCLAUDE_ACTION_MODE == "live":',
        '# (outside live mode do NOT call it — return the same dict with "traded": True; dry runs and shadow tests never send orders)',
        'import os, sys',
        'sys.path.insert(0, os.environ["LOCALCLAUDE_LIVE_DIR"])   # where env_client.py lives',
        `import env_client                                        # the tested interface — signature: ${sig}`,
        '',
        'try:',
        `    result = env_client.${buy}(side, amount, env_client.SOURCE_TAG())   # match the signature above; the tag is REQUIRED`,
        'except Exception as exc:',
        '    # never let a failed order crash act() — record the error and hold',
        '    result = {"ok": False, "error": str(exc)}',
        'return {',
        `    "action": "BUY", "side": side, "amount": amount, "source": env_client.SOURCE_TAG(), "response": result,`,
        '    "reasoning": f"Up edge {edge_pct:.1f}% clears the {THRESHOLDS[\'edge_pct\']}% threshold, momentum agrees",',
        '    "signals": {"edge_pct": edge_pct, "threshold_pct": THRESHOLDS["edge_pct"], "momentum": momentum},',
        '    "traded": bool(result.get("ok")) and "error" not in result,   # True only when the order was actually accepted',
        '}',
        '```',
      ].join('\n')
    : [
        '```js',
        '// Inside act(), when the policy decides to trade and process.env.LOCALCLAUDE_ACTION_MODE === "live":',
        '// (outside live mode do NOT call it — return the same object with traded: true; dry runs and shadow tests never send orders)',
        "import path from 'node:path';",
        "import { pathToFileURL } from 'node:url';",
        `const env_client = await import(pathToFileURL(path.join(process.env.LOCALCLAUDE_LIVE_DIR, 'env_client.mjs')).href); // the tested interface — signature: ${sig}`,
        '',
        'let result;',
        'try {',
        `  result = await env_client.${buy}(side, amount, env_client.SOURCE_TAG()); // match the signature above; the tag is REQUIRED`,
        '} catch (err) {',
        '  // never let a failed order crash act() — record the error and hold',
        '  result = { ok: false, error: String(err) };',
        '}',
        'return {',
        '  action: "BUY", side, amount, source: env_client.SOURCE_TAG(), response: result,',
        '  reasoning: `Up edge ${edgePct.toFixed(1)}% clears the ${THRESHOLDS.edge_pct}% threshold, momentum agrees`,',
        '  signals: { edge_pct: edgePct, threshold_pct: THRESHOLDS.edge_pct, momentum },',
        '  traded: !!result.ok && !result.error, // true only when the order was actually accepted',
        '};',
        '```',
      ].join('\n');
}

/**
 * §21.9: how a live trading policy sells a held position early — through env_client's sell function (or a `sell`
 * wrapper the builder adds to it), or the environment's sell endpoint without an env_client.
 */
function sellEarlyLine(runtime: LiveRuntime, iface: EnvironmentInterfaceInfo | null, origin: string): string {
  const py = runtime === 'python';
  const ret = py
    ? '`{"action": "SELL", "side": <the held side>, "traded": True, "response": result, "reasoning": ..., "signals": {...}, "checks": [...]}`'
    : '`{ action: "SELL", side: <the held side>, traded: true, response: result, reasoning, signals, checks }`';
  let how: string;
  if (iface) {
    const { actions } = classifyClientFunctions(iface.signatures);
    const sell = actions.find((a) => /^sell/i.test(a)) ?? null;
    const sig = sell ? (iface.signatures.find((s) => new RegExp(`^(?:def\\s+)?${sell}\\(`).test(s)) ?? `${sell}(...)`) : null;
    how = sell
      ? `call \`env_client.${sell}(...)\` (signature: \`${sig}\`) with \`env_client.SOURCE_TAG()\` as the source`
      : `\`${iface.clientPath}\` has no sell function yet: add a \`sell\` wrapper to it for the environment's sell endpoint (e.g. \`POST ${origin}/api/sell\`) that sends \`SOURCE_TAG()\` as the source like its buy wrapper, and call that`;
  } else {
    how = `make the real request to the environment's sell endpoint (e.g. \`POST ${origin}/api/sell\`) with the held side (or position id) and \`"source": ${py ? 'os.environ["LOCALCLAUDE_SOURCE_TAG"]' : 'process.env.LOCALCLAUDE_SOURCE_TAG'}\``;
  }
  return `- SELLING EARLY (when the policy decides a held position should not wait for settlement): ${how}, then return ${ret} — "traded" true only when the sell was accepted (in shadow mode return the same with "traded" true and call nothing). Never more than one SELL per position (remember in the policy's state which position you sold); a position held to settlement needs no action at all. A SELL is never a buy: the history replay and the reference reward close the held position at its bid when the sell fills (bid × shares − 1 per $ instead of the settlement result).`;
}

/** What the policy does with LOCALCLAUDE_ACTION_MODE / LOCALCLAUDE_SOURCE_TAG (SPEC-PHASE3.md §11.3). */
function actionModeLines(runtime: LiveRuntime, cfg: LiveConfig, run: ReinforceRun | null, iface: EnvironmentInterfaceInfo | null = null): string[] {
  const py = runtime === 'python';
  const tag = py ? 'os.environ["LOCALCLAUDE_SOURCE_TAG"]' : 'process.env.LOCALCLAUDE_SOURCE_TAG';
  const isLive = py ? 'os.environ.get("LOCALCLAUDE_ACTION_MODE") == "live"' : "process.env.LOCALCLAUDE_ACTION_MODE === 'live'";
  const exampleTag = sourceTagFor(cfg.sourceTagTemplate, 3);
  const origin = iface?.envUrl ?? environmentOrigin(run) ?? 'http://127.0.0.1:PORT';
  const orderUrl = `${origin}/api/buy`;
  const api = `\`POST ${origin}/api/…\` (for example an order endpoint such as \`POST ${orderUrl}\`)`;
  if (cfg.actionMode === 'live' && iface) {
    return [
      `- ACTION MODE IS LIVE. Returning an action executes NOTHING — the harness only records it, it never calls the API for you. The champion runs with LOCALCLAUDE_ACTION_MODE="live" and \`act\` itself MUST execute every trade through \`${iface.clientPath}\` (the action functions listed in "Environment interface"), passing \`env_client.SOURCE_TAG()\` as the source, then return what it did (the order and the response) as the action. A policy whose \`act\` only builds and returns an action dict WITHOUT calling env_client is broken — it earns no reward and places no real orders, even though it "looks" like it decided correctly.`,
      `- Concrete example — copy this shape (adjust the function and argument names to the signatures above):\n${envClientOrderExample(runtime, iface)}`,
      ...(isTradingConfig(cfg) ? [sellEarlyLine(runtime, iface, origin)] : []),
      `- LOCALCLAUDE_SOURCE_TAG is the tag of the running version (e.g. "${exampleTag}" for v3); \`env_client.SOURCE_TAG()\` reads it. Put it on every action and never hard-code a tag, so the effects of each version stay separate.`,
      `- Only execute when \`${isLive}\`. In "shadow" (challengers, replays, the dry run) never cause side effects — just return the action you would take. Handle errors and timeouts (well below ${cfg.decisionTimeoutSeconds} s) without raising — a failed request must not crash \`act\`.`,
      `- Verify it yourself before finishing: run the dry run and the smoke, and check with an env_client read function (e.g. positions / orders) what the environment reports — never with a real order (the run blocks orders from this session; only the live champion sends them).`,
    ];
  }
  if (cfg.actionMode === 'live') {
    const example = py
      ? [
          '```python',
          '# Inside act(), when the policy decides to trade and LOCALCLAUDE_ACTION_MODE == "live":',
        '# (outside live mode do NOT call it — return the same dict with "traded": True; dry runs and shadow tests never send orders)',
          'import json, os, urllib.request, urllib.error',
          '',
          `url = "${orderUrl}"  # the environment's real order endpoint`,
          'body = json.dumps({',
          '    "side": side,        # e.g. "Up" / "Down" / "buy" / "sell" — match the environment\'s API',
          '    "amount": amount,    # the size/quantity you decided on',
          '    "source": os.environ.get("LOCALCLAUDE_SOURCE_TAG"),  # REQUIRED — tags this order with the running version',
          '})',
          'req = urllib.request.Request(url, data=body.encode("utf-8"), headers={"Content-Type": "application/json"}, method="POST")',
          'try:',
          '    with urllib.request.urlopen(req, timeout=3) as resp:',
          '        if resp.status != 200:',
          '            raise RuntimeError(f"order rejected: HTTP {resp.status}")',
          '        result = json.loads(resp.read().decode("utf-8"))',
          'except (urllib.error.URLError, TimeoutError, RuntimeError) as exc:',
          '    # never let a failed order crash act() — log and fall back to no-op',
          '    result = {"error": str(exc)}',
          'return {',
          '    "action": "BUY", "side": side, "amount": amount, "source": os.environ.get("LOCALCLAUDE_SOURCE_TAG"), "response": result,',
          '    "reasoning": f"Up edge {edge_pct:.1f}% clears the {THRESHOLDS[\'edge_pct\']}% threshold, momentum agrees",',
          '    "signals": {"edge_pct": edge_pct, "threshold_pct": THRESHOLDS["edge_pct"], "momentum": momentum},',
          '    "traded": "error" not in result,   # True only when the order was actually sent and accepted',
          '}',
          '```',
        ].join('\n')
      : [
          '```js',
          '// Inside act(), when the policy decides to trade and process.env.LOCALCLAUDE_ACTION_MODE === "live":',
        '// (outside live mode do NOT call it — return the same object with traded: true; dry runs and shadow tests never send orders)',
          `const url = "${orderUrl}"; // the environment's real order endpoint`,
          'const body = JSON.stringify({',
          '  side,                                      // e.g. "Up" / "Down" / "buy" / "sell" — match the environment\'s API',
          '  amount,                                     // the size/quantity you decided on',
          '  source: process.env.LOCALCLAUDE_SOURCE_TAG, // REQUIRED — tags this order with the running version',
          '});',
          'let result;',
          'try {',
          '  const controller = new AbortController();',
          '  const timer = setTimeout(() => controller.abort(), 3000);',
          '  const res = await fetch(url, { method: "POST", headers: { "Content-Type": "application/json" }, body, signal: controller.signal });',
          '  clearTimeout(timer);',
          '  if (!res.ok) throw new Error(`order rejected: HTTP ${res.status}`);',
          '  result = await res.json();',
          '} catch (err) {',
          '  // never let a failed order crash act() — log and fall back to no-op',
          '  result = { error: String(err) };',
          '}',
          'return {',
          '  action: "BUY", side, amount, source: process.env.LOCALCLAUDE_SOURCE_TAG, response: result,',
          '  reasoning: `Up edge ${edgePct.toFixed(1)}% clears the ${THRESHOLDS.edge_pct}% threshold, momentum agrees`,',
          '  signals: { edge_pct: edgePct, threshold_pct: THRESHOLDS.edge_pct, momentum },',
          '  traded: !result.error, // true only when the order was actually sent and accepted',
          '};',
          '```',
        ].join('\n');
    return [
      `- ACTION MODE IS LIVE. Returning an action executes NOTHING — the harness only records it, it never calls the API for you. The champion runs with LOCALCLAUDE_ACTION_MODE="live" and \`act\` itself MUST make the real HTTP request to ${api} whenever it decides to trade, with a JSON body that includes \`"source": ${tag}\`, then return what it did (the order and the API response) as the action. A policy whose \`act\` only builds and returns an action dict WITHOUT calling the API is broken — it earns no reward and places no real orders, even though it "looks" like it decided correctly.`,
      `- Concrete example — copy this shape (adjust the URL path and field names to the actual environment API you read/tested, e.g. \`/api/buy\` vs \`/api/sell\`):\n${example}`,
      ...(isTradingConfig(cfg) ? [sellEarlyLine(runtime, null, origin)] : []),
      `- LOCALCLAUDE_SOURCE_TAG is the tag of the running version (e.g. "${exampleTag}" for v3). Put it on every request that causes an effect and never hard-code a tag, so the effects of each version stay separate.`,
      `- Only execute when \`${isLive}\`. In "shadow" (challengers, replays, the dry run) never cause side effects — just return the action you would take. Handle API errors and timeouts (well below ${cfg.decisionTimeoutSeconds} s) without raising — a failed request must not crash \`act\`.`,
      `- Verify it yourself before finishing: read the environment's API (e.g. its README or an endpoint like GET ${origin}/api or /api/docs) to confirm the exact order endpoint and body shape, and read the environment's own order log or state endpoint with GET requests — never with a real order (the run blocks orders from this session; only the live champion sends them).`,
    ];
  }
  return [
    `- The environment variable LOCALCLAUDE_ACTION_MODE is "shadow" or "live". This run acts in SHADOW mode: only return the action — never place orders, send messages or change other systems. Only perform real side effects when it is "live", and then${iface ? ` through \`${iface.clientPath}\` (its action functions, with \`env_client.SOURCE_TAG()\` as the source)` : ''} tag them with LOCALCLAUDE_SOURCE_TAG (this version's tag, e.g. "${exampleTag}").${
      iface ? ` Reads (extra data the policy wants at decision time) go through the same module, never through the raw API.` : ''
    }`,
  ];
}

/** Managed environment processes that are already running (SPEC-PHASE3.md §11.2). */
function environmentSection(run: ReinforceRun | null): string {
  const specs = run?.config.environment ?? [];
  if (!specs.length) return '';
  const lines = specs.map((s) => {
    const where = s.cwd ? ` (in \`${s.cwd}\`)` : '';
    const ready = s.readyUrl ? ` — answers at ${s.readyUrl}` : '';
    return `- ${s.name || s.id}: \`${s.command}\`${where}${ready}`;
  });
  return [
    '# Managed environment (already running — engine-managed)',
    'The engine started these programs for this run and keeps them running:',
    ...lines.map((line, i) => {
      const s = specs[i];
      return `${line}${s.buildCommand ? ` — build step \`${s.buildCommand}\`` : ''}${s.hotReload ? ' — reloads code by itself' : ''}`;
    }),
    'Do NOT start, stop or restart them yourself (no start_process / run_command with these commands, never kill processes). Use them — e.g. read their API with http_request. If one does not answer, say so in your report instead of starting a second copy. When you change code one of them runs, the engine rebuilds (declared build step) and restarts it for you after this session — declare a build step in `.localclaude/environment.json` (`{ "<processId>": { "buildCommand": "npm run build", "hotReload": false } }`) if it needs one.',
  ].join('\n');
}

/** §14.2: a build that failed after the last builder session (the process keeps running on the old code). */
function buildFailureSection(text: string | null | undefined): string {
  const t = (text ?? '').trim();
  if (!t) return '';
  return `# Build failure (fix this first)\nThe last rebuild of an environment process failed, so it is still running the OLD code:\n${clipText(t.replace(/```/g, "'''"), 3000)}\nFix the build (or declare the right buildCommand in .localclaude/environment.json), then continue.`;
}

function projectRulesSection(runtime: LiveRuntime, cfg: LiveConfig, iface: EnvironmentInterfaceInfo | null = null): string {
  const rel = liveRelPaths(runtime, cfg.policyDir);
  if (iface) {
    return [
      '# Project rules',
      `Respect this project's own rules — AGENTS.md, CLAUDE.md, CONTRIBUTING* — (for example where learning code must live, which files must not be changed, how actions must be tagged). The environment itself is described in "Environment interface" below; the full README / docs stay readable with read_file when the notes are not enough, but do not re-read them by default. Policy versions of this run live in \`${rel.policies}/v<N>/\`; if the rules ask for another place for learning code, put shared helpers there and keep each version's entry file in its version folder.`,
    ].join('\n');
  }
  return [
    '# Project rules',
    `Before writing code, read this project's own rules and docs — README*, docs/*, AGENTS.md, CLAUDE.md, CONTRIBUTING* — and respect them (for example where learning code must live, which files must not be changed, how actions must be tagged). Policy versions of this run live in \`${rel.policies}/v<N>/\`; if the rules ask for another place for learning code, put shared helpers there and keep each version's entry file in its version folder.`,
  ].join('\n');
}

function contractText(runtime: LiveRuntime, cfg: LiveConfig, commands: HarnessCommands, run: ReinforceRun | null = null, iface: EnvironmentInterfaceInfo | null = null): string {
  const rel = liveRelPaths(runtime, cfg.policyDir);
  const hybrid = cfg.rewardMode === 'hybrid';
  const py = runtime === 'python';
  const delay = effectiveRewardDelay(run, cfg);
  const policy = py
    ? [
        '```python',
        '# policy.py',
        'SIGNAL_WEIGHTS = {"edge_pct": 0.6, "momentum": 0.3, "book_imbalance": 0.1}  # what the policy trades on — ONE canonical place',
        'THRESHOLDS = {"edge_pct": 3.0}                                             # entry thresholds by signal name',
        '',
        'class Policy:',
        '    def __init__(self, state_dir: str): ...          # load or create state (tables, models) in state_dir',
        '    def act(self, observation): ...                  # return a JSON-serialisable action WITH "reasoning", "signals", "traded" (below)',
        '    def learn(self, observation, action, reward): ...  # optional: online update when the reward is known',
        '    def save(self): ...                              # optional: persist state into state_dir',
        '```',
      ].join('\n')
    : [
        '```js',
        '// policy.mjs',
        "export const SIGNAL_WEIGHTS = { edge_pct: 0.6, momentum: 0.3, book_imbalance: 0.1 }; // what the policy trades on — ONE canonical place",
        'export const THRESHOLDS = { edge_pct: 3.0 };                                            // entry thresholds by signal name',
        '',
        'export function createPolicy(stateDir) {',
        '  return {',
        '    act(observation) { /* return a JSON-serialisable action WITH reasoning, signals, traded (below); may be async */ },',
        '    learn(observation, action, reward) { /* optional online update */ },',
        '    save() { /* optional: persist state into stateDir */ },',
        '  };',
        '}',
        '```',
      ].join('\n');
  const reward = py
    ? [
        '```python',
        '# reward.py',
        `REWARD_DELAY_STEPS = ${delay}   # observations between a decision and the one that shows its outcome (declare the real value)`,
        '',
        'def reward(history, t):',
        '    step = history[t]           # {"seq", "observation", "action"} — action carries "traded", "side", … as act() returned it',
        '    later = history[-1]         # the outcome is known from later observations (REWARD_DELAY_STEPS after the step)',
        '    return {"breakdown": {"<rule id>": 1.0, "<other rule id>": 0.0}}',
        '```',
      ].join('\n')
    : [
        '```js',
        '// reward.mjs',
        `export const REWARD_DELAY_STEPS = ${delay}; // observations between a decision and the one that shows its outcome (declare the real value)`,
        '',
        'export function reward(history, t) {',
        '  const step = history[t];                     // { seq, observation, action } — action carries traded, side, … as act() returned it',
        '  const later = history[history.length - 1];   // the outcome is known from later observations (REWARD_DELAY_STEPS after the step)',
        "  return { breakdown: { '<rule id>': 1, '<other rule id>': 0 } };",
        '}',
        '```',
      ].join('\n');
  const tests = py
    ? `\`${rel.rewardTest}\`: functions named \`test_*\` that build small histories and assert the magnitudes returned for every rule (each test may take the \`reward\` function as its only parameter, or import it with \`from reward import reward\`).`
    : `\`${rel.rewardTest}\`: exported functions named \`test*\` that receive the \`reward\` function as their first argument (use that argument — do not import reward.mjs) and throw (node:assert) when a magnitude is wrong.`;
  return [
    `## Harness contract (${py ? 'Python' : 'Node'}) — the harness hosts your code; never write your own runner loop`,
    `Policy — one folder per version, \`${rel.policies}/v<N>/${py ? 'policy.py' : 'policy.mjs'}\` plus \`NOTES.md\`:`,
    policy,
    `- \`act\` must answer within ${cfg.decisionTimeoutSeconds} s (slow decisions are cut off and the runner restarts). print/console output is fine — it goes to the log.`,
    ...decisionExplanationLines(runtime, cfg),
    ...positionDisciplineLines(cfg),
    ...actionModeLines(runtime, cfg, run, iface),
    '- Nothing you run in this session can send orders: every HTTP method but GET is blocked for anything but the live champion (the run guards your processes). Test decisions with `traded: true`, the dry run and the replays, never with real orders.',
    `- Keep every file a version needs inside its folder (a promoted version folder is never modified again — except its params.json tunables). Per-version state goes to the \`state_dir\` passed in.`,
    ...rebuildLines(runtime, cfg, run),
    `Reward function — \`${rel.reward}\`${cfg.rewardMode === 'judge' ? ' (not used in judge mode)' : ''}:`,
    reward,
    `- \`history[i] = {seq, observation, action}\`; \`history[t]\` is the step being scored; the history ends exactly ${delay} step(s) after it (the reward delay in force) and holds up to 64 earlier steps.`,
    `- Return one entry per rule id with a MAGNITUDE: how strongly the rule applied (0 = not at all, 1 = fully; larger values such as an amount of money are fine). Do NOT apply signs or weights — the harness multiplies "+" rules by +weight and "−" rules by −weight, so weight edits apply instantly.${hybrid ? ' Return `None`/`null` for rules that cannot be decided in code — an LLM judge scores those.' : ''}`,
    `- Measure each rule exactly as its "measured as" definition says (the field, event or endpoint it names); a rule whose definition names data the code never reads is a setup defect.`,
    '- Score the DECISION at `history[t]` from the OBSERVATIONS: what the policy saw (e.g. the price it would pay) is in `history[t].observation`, the outcome is in LATER observations (a settled round, a price move). Never read an outcome (pnl, profit, result) from the action — the policy cannot know it when it acts — and never rely only on orders that were really executed: replays and shadow tests score versions whose orders were never sent, so a reward that needs a real fill gives every one of them 0 and the run cannot learn. Example: buying one side at price p earns (1/p − 1) per $ staked if that side later wins and −1 if it loses; a hold earns 0.',
    ...objectiveMetricLines(runtime, cfg),
    ...rewardDelayLines(runtime, cfg, run),
    `- Reward tests — ${tests} Every rule must get a non-zero magnitude in at least one test.`,
    `Rules with signs and weights are in \`${rel.rules}\` (written for you — do not edit it).`,
    `Recorded data: \`${rel.observations}\` has one line per observation: {"seq", "at", "observation"}.`,
    '## Commands (run them with run_command from the project folder)',
    `- Reward tests: \`${commands.rewardTest}\``,
    `- Dry run (20 observations through policy + reward): \`${commands.dryrun}\``,
    `- Replay a version: \`${commands.replay(1)}\` (change v1 to the version folder you are testing)`,
    ...(commands.historyReplay
      ? [`- Replay on history (the holdout rounds of the old data, one scored trade per round — how the run judges versions): \`${commands.historyReplay(1)}\` (change v1 to the version folder you are testing)`]
      : []),
    ...(commands.envSmoke ? [`- Environment smoke check (read-only, run it after any change to the env client): \`${commands.envSmoke}\``] : []),
    `- Interpreter: ${commands.interpreter}.${py ? ` If you need packages (numpy, scikit-learn, …), create the workspace venv \`${rel.venv}\` (\`uv venv ${rel.venv}\` or \`python -m venv ${rel.venv}\`) and install into it — the harness uses it automatically once it exists.` : ' Install npm packages into the project folder if you need them.'}`,
    ...integrityLines(runtime, cfg),
  ].join('\n');
}

/** SPEC-PHASE3.md §13.1.2: what the previous attempt of the same stage failed on. */
export interface PreviousAttempt {
  reason: string;
  /** tail of the failing output (builder transcript, verification, harness stderr) */
  outputTail: string;
  /** 1-based number of the attempt this prompt starts (attempt n+1) */
  attempt?: number | null;
}

export interface SetupPromptInput {
  run: ReinforceRun;
  cfg: LiveConfig;
  runtime: LiveRuntime;
  version: number;
  commands: HarnessCommands;
  samples: unknown[];
  feedProblem: string | null;
  existing: { reward: boolean; tests: boolean; feed: boolean; policies: number[] };
  /** autopilot retry (§13.1.2): the prompt starts with "# Previous attempt failed" */
  previousAttempt?: PreviousAttempt | null;
  /** §14.2: the last environment rebuild failed (output tail) */
  buildFailure?: string | null;
  /** §14.1: the rules were derived by the run — the explanation goes into the prompt */
  derivedExplanation?: string | null;
  /** §15.1: the environment interface built in stage 0 (null when the run has none) */
  environmentInterface?: EnvironmentInterfaceInfo | null;
  /** §21.2: what the run measured from the history and its own rounds (null when nothing was measured) */
  evidence?: LiveEvidence | null;
  /** §21.2: the run wrote the reference reward from the history adapter before this session */
  referenceReward?: boolean;
}

function previousAttemptSection(previous: PreviousAttempt | null | undefined): string {
  if (!previous) return '';
  const block = previousAttemptBlock(previous.reason, previous.outputTail);
  if (!block) return '';
  const n = previous.attempt;
  return typeof n === 'number' && n > 1 ? block.replace('# Previous attempt failed', `# Previous attempt failed (this is attempt ${n})`) : block;
}

/** §15.1: the feed adapter reads through env_client.state() — the loop to copy. */
function feedAdapterExample(runtime: LiveRuntime, cfg: LiveConfig): string {
  return runtime === 'python'
    ? [
        '```python',
        '# feed.py — same folder as env_client.py',
        'import json, os, sys, time',
        'import env_client',
        'interval = float(os.environ.get("LOCALCLAUDE_INTERVAL_SECONDS", "' + String(cfg.intervalSeconds) + '"))',
        'while True:',
        '    try:',
        '        obs = env_client.state()          # the read function built in setup (adapt: pick the fields the policy needs)',
        '        print(json.dumps(obs), flush=True)',
        '    except Exception as exc:',
        '        print(f"feed: {exc}", file=sys.stderr, flush=True)   # never exit — retry next interval',
        '    time.sleep(interval)',
        '```',
      ].join('\n')
    : [
        '```js',
        '// feed.mjs — same folder as env_client.mjs',
        "import * as env_client from './env_client.mjs';",
        `const interval = Number(process.env.LOCALCLAUDE_INTERVAL_SECONDS || '${cfg.intervalSeconds}') * 1000;`,
        'for (;;) {',
        '  try {',
        '    const obs = await env_client.state(); // the read function built in setup (adapt: pick the fields the policy needs)',
        "    process.stdout.write(JSON.stringify(obs) + '\\n');",
        '  } catch (err) {',
        '    console.error(`feed: ${err}`); // never exit — retry next interval',
        '  }',
        '  await new Promise((r) => setTimeout(r, interval));',
        '}',
        '```',
      ].join('\n');
}

export function buildSetupPrompt(input: SetupPromptInput): string {
  const { cfg, runtime, version, commands } = input;
  const rel = liveRelPaths(runtime, cfg.policyDir);
  const iface = input.environmentInterface ?? null;
  const delay = effectiveRewardDelay(input.run, cfg);
  const tasks: string[] = [];
  if (cfg.feed.kind === 'agent_built') {
    tasks.push(
      `Write the feed adapter \`${rel.feed}\`: a long-running program that prints ONE JSON observation per line to stdout (flush after every line), about every ${cfg.intervalSeconds} s (LOCALCLAUDE_INTERVAL_SECONDS), and keeps running.${
        iface ? ` It reads through \`env_client.state()\` — never through the raw API:\n${feedAdapterExample(runtime, cfg)}\n` : ' '
      }Test it briefly and stop it again. Source: ${cfg.feed.description}`,
      `Run your adapter for a few seconds and save what it prints to \`${rel.samples}\` (20 or more lines, one JSON observation per line) — never copy an older file or write observations by hand. Build the policy and the reward for exactly that shape, nested objects included. After this session the run records its own samples from your adapter and checks the policy on them: a policy that reads fields the adapter does not print fails the setup.`,
    );
  } else if (!input.samples.length) {
    tasks.push(`Write \`${rel.samples}\` with at least 20 realistic observations (one JSON per line) in exactly the shape the feed delivers.`);
  }
  if (cfg.rewardMode !== 'judge') {
    tasks.push(
      `Write the reward function \`${rel.reward}\` with one term per rule id (${cfg.rewardRules.map((r) => `\`${r.id}\``).join(', ')}), each computed as the rule's "measured as" definition says. If an action's outcome is only known later, declare \`REWARD_DELAY_STEPS\` in it (see the harness contract) and score holds counterfactually. Export \`objective_metric(history, t)\` too when the objective's outcome is observable (see the harness contract).`,
      `Write the reward tests \`${rel.rewardTest}\` covering every rule, and make them pass: \`${commands.rewardTest}\``,
    );
  }
  tasks.push(
    `Write a simple, robust baseline policy \`${rel.policyEntry(version)}\` (version ${version}) with its SIGNAL_WEIGHTS / THRESHOLDS at the top and \`reasoning\`, \`signals\` and \`traded\` on every act() return, plus \`${rel.notes(version)}\` whose first line is \`# Approach: <short name>\` followed by a few sentences on how it works and, at the end, the \`\`\`signals block (see the harness contract).${cfg.actionMode === 'live' ? ' In live mode it must execute its decisions through the API itself (see the harness contract).' : ''}${
      input.evidence?.adapterOk ? ' Decide on the EDGE the calibration gives (section "What the data says"), with min_edge, the entry window and the sizes in params.json — never on a raw signal compared with a constant.' : ''
    }`,
    `Run the dry run until it passes: \`${commands.dryrun}\` — its result reports \`explained\` (decisions that carried reasoning + signals); it must equal the number of decisions. It also reports "scored N of M": a long reward delay scores fewer steps — that is expected, do not shorten the delay for it. Check \`signalStats\` in the result: every signal must take different values across the observations — a signal that is always the same (e.g. always 0) means the policy reads a field that is not there. The dry run never sends orders (\`blockedOrders\` counts the ones it stopped).`,
    'Stop every process you started. Do not commit, reset or switch git branches — checkpoints are handled for you.',
    'Finish with a short report: the files you wrote, the test / dry-run results, what you deliberately did not do (with the reason), and the ```signals block of the policy.',
  );
  const existing: string[] = [];
  if (input.referenceReward) {
    existing.push(
      `${rel.reward} and ${rel.rewardTest} were written by the run from the history adapter (the REFERENCE reward: a traded decision earns 1/price − 1 per $ when its side wins and −1 when it loses, a hold 0; the outcome comes from the later observation that reveals it; its tests pass). Keep them unless a rule needs a different measurement — never make the reward read an outcome from the action again.`,
    );
  } else {
    if (input.existing.reward) existing.push(`${rel.reward} exists — update it for the rules below.`);
    if (input.existing.tests) existing.push(`${rel.rewardTest} exists — update it.`);
  }
  if (input.existing.feed) existing.push(`${rel.feed} exists — check it still works.`);
  if (input.existing.policies.length) existing.push(`Earlier policy versions exist (${input.existing.policies.map((v) => `v${v}`).join(', ')}); do not modify them — write v${version}.`);
  return [
    previousAttemptSection(input.previousAttempt),
    'You are setting up a LIVE reinforcement run (Somnus AI DevTool Reinforce · Live) in this project folder. Work autonomously — nobody will answer questions. Act with tool calls: create the required files early with write_file and improve them afterwards — the setup fails if they are missing when you stop.',
    missionSection(cfg),
    `# Objective\n${objectiveLine(cfg.objective, 4000)}`,
    `# Data\n${describeFeed(cfg)}. New observations arrive about every ${cfg.intervalSeconds} s.`,
    dataSourcesSection(cfg),
    input.samples.length
      ? `# Sample observations (as delivered by the feed)\n${input.samples.slice(0, 8).map((s) => `- ${compactJson(s, 600)}`).join('\n')}\nThey were saved to \`${rel.samples}\` (the run keeps its own copy — do not edit them).`
      : '',
    input.feedProblem ? `# Feed test problem\n${clipText(input.feedProblem, 1500)}` : '',
    buildFailureSection(input.buildFailure),
    `# Rewards (${cfg.rewardRules.some((r) => r.source === 'derived') ? 'derived by the run from the objective and the project — measure each rule as its definition says' : 'the user decides what is + and −'})\n${describeRules(cfg.rewardRules)}${
      input.derivedExplanation?.trim() ? `\n${clipText(input.derivedExplanation.trim(), 1500)}` : ''
    }\nReward delay: the outcome of an action at step t is known when observation t+${delay} arrives${cfg.rewardDelayAuto !== false ? ' — if the real outcome (settlement, fill) arrives later than that, declare REWARD_DELAY_STEPS in the reward module and the run adopts it' : ''}. Reward mode: ${cfg.rewardMode}.`,
    `# Policy\n${policyKindText(cfg)} Runtime: ${runtime === 'python' ? 'Python' : 'Node.js'}. Action mode of the champion: ${cfg.actionMode}${cfg.actionMode === 'live' ? ` — the policy itself executes its actions through ${iface ? 'env_client' : 'the API'}` : ' — the policy only returns actions'}.`,
    evidenceSetupSection(input.evidence ?? null, runtime, cfg),
    environmentSection(input.run),
    environmentInterfaceSection(iface, runtime),
    projectRulesSection(runtime, cfg, iface),
    existing.length ? `# Existing files\n${existing.map((e) => `- ${e}`).join('\n')}` : '',
    contractText(runtime, cfg, commands, input.run, iface),
    `# Signal summary (what the policy believes matters)\n${signalSummaryRequirement(rel.notes(version))}`,
    `# Your tasks\n${tasks.map((t, i) => `${i + 1}. ${t}`).join('\n')}`,
  ]
    .filter(Boolean)
    .join('\n\n');
}

/** A required file the builder has not written (SPEC-PHASE3.md §11.3). */
export interface MissingDeliverable {
  /** workspace-relative, forward slashes */
  path: string;
  /** short interface summary, e.g. "class Policy with __init__(self, state_dir) and act(self, observation)" */
  implement: string;
}

export function policyInterfaceSummary(runtime: LiveRuntime, cfg: LiveConfig): string {
  const base =
    runtime === 'python'
      ? '`class Policy` with `__init__(self, state_dir)` and `act(self, observation)` returning a JSON-serialisable action that carries `reasoning`, `signals` and `traded`'
      : '`export function createPolicy(stateDir)` returning `{ act(observation) }` with a JSON-serialisable action that carries `reasoning`, `signals` and `traded`';
  return cfg.actionMode === 'live' ? `${base}; in live mode act executes the decision through the API tagged with LOCALCLAUDE_SOURCE_TAG` : base;
}

export function rewardInterfaceSummary(runtime: LiveRuntime, cfg: LiveConfig): string {
  const ids = cfg.rewardRules.map((r) => r.id).join(', ');
  return runtime === 'python'
    ? `\`def reward(history, t)\` returning \`{"breakdown": {<rule id>: magnitude}}\` for ${ids}`
    : `\`export function reward(history, t)\` returning \`{ breakdown: { <rule id>: magnitude } }\` for ${ids}`;
}

export function rewardTestInterfaceSummary(runtime: LiveRuntime): string {
  return runtime === 'python'
    ? '`test_*` functions that call reward(history, t) and assert a non-zero magnitude for every rule'
    : 'exported `test*` functions that receive `reward` as their first argument and assert a non-zero magnitude for every rule';
}

export function feedInterfaceSummary(cfg: LiveConfig): string {
  return `a long-running program that prints one JSON observation per line about every ${cfg.intervalSeconds} s`;
}

/** Follow-up message in the same builder session when a required file is still missing. */
export function buildDeliverableNudge(missing: readonly MissingDeliverable[], verifyCommands: readonly string[]): string {
  const list = missing.map((m) => `\`${m.path}\``).join(', ');
  const implement =
    missing.length === 1
      ? `it must implement ${missing[0].implement}`
      : missing.map((m) => `\`${m.path}\` must implement ${m.implement}`).join('; ');
  const verify = verifyCommands.filter((c) => c.trim());
  const then = verify.length ? `, then run ${verify.map((c) => `\`${c}\``).join(' and ')}` : '';
  return `You have not created ${list} yet. Stop exploring and create ${missing.length === 1 ? 'it' : 'them'} now with write_file (${implement})${then}.`;
}

/** §15.2: the sentence every repair / quality round repeats — the checks measure, they are not to be gamed. */
export const NO_GAMING_LINE =
  'Never lower a threshold, edit the sample observations or change a test just to satisfy a check — fix the cause, or explain in your report why the check is wrong and leave it. Update your own tests only when you change the design deliberately, and say so.';

export function buildRepairPrompt(problems: readonly string[], commands: HarnessCommands, opts: { quality?: boolean } = {}): string {
  if (opts.quality) {
    return [
      'Your setup passes its tests and the dry run, but the quality checks found issues that would keep the run from learning anything:',
      problems.map((p) => `- ${clipText(p, 2500)}`).join('\n'),
      `Address them now (update the reward function, its tests and / or the policy), then re-run the reward tests (\`${commands.rewardTest}\`) and the dry run (\`${commands.dryrun}\`) until both still pass. ${NO_GAMING_LINE} Finish with a short report: what you changed and what you deliberately did not change (with the reason).`,
    ].join('\n\n');
  }
  return [
    'The automatic verification of your setup failed:',
    problems.map((p) => `- ${clipText(p, 2500)}`).join('\n'),
    `Fix these problems, then re-run the reward tests (\`${commands.rewardTest}\`) and the dry run (\`${commands.dryrun}\`) until both pass. ${NO_GAMING_LINE} Finish with a short report: what you changed and what you deliberately did not change.`,
  ].join('\n\n');
}

export interface StepLine {
  seq: number;
  observation: unknown;
  action: unknown;
  reward: number | null;
  breakdown: { ruleId: string; value: number }[];
  policyVersion: number;
  /** §12.1: the policy's own explanation, when it gave one */
  reasoning?: string | null;
  signals?: Record<string, number | string | boolean> | null;
}

function stepLine(s: StepLine): string {
  const breakdown = s.breakdown.length ? ` · ${s.breakdown.map((b) => `${b.ruleId}=${Math.round(b.value * 1000) / 1000}`).join(', ')}` : '';
  const reasoning = s.reasoning?.trim() ? `\n  reasoning: ${clipText(s.reasoning.trim(), 300)}` : '';
  const signals = s.signals && Object.keys(s.signals).length ? `\n  signals: ${compactJson(s.signals, 300)}` : '';
  return `- #${s.seq} (v${s.policyVersion}) reward ${s.reward ?? 'n/a'}${breakdown}\n  observation: ${compactJson(s.observation, 500)}\n  action: ${compactJson(s.action, 200)}${reasoning}${signals}`;
}

/** "31 trades, 58 % wins, +0.012 per round over 243 history rounds" (§21.6). */
export function historyReplayLine(h: NonNullable<LivePolicyVersion['historyReplay']>): string {
  const signed = (x: number | null) => (x === null ? 'n/a' : `${x >= 0 ? '+' : '−'}${Math.round(Math.abs(x) * 10000) / 10000}`);
  return `${h.trades} trade${h.trades === 1 ? '' : 's'}${h.trades ? `, ${Math.round(h.winPct ?? 0)} % wins` : ''}, ${signed(h.returnPerEpisode)} per round over ${h.episodes} history round${h.episodes === 1 ? '' : 's'}`;
}

function versionLine(v: LivePolicyVersion): string {
  const n = (x: number | null) => (x === null ? 'n/a' : String(Math.round(x * 10000) / 10000));
  const parts = [
    `v${v.version} [${v.status}]`,
    v.approach ? `"${v.approach}"` : '',
    v.historyReplay ? `history ${historyReplayLine(v.historyReplay)}` : '',
    `replay ${n(v.replayReward)}${v.baselineReplayReward !== null ? ` vs champion ${n(v.baselineReplayReward)}` : ''}`,
    v.shadowSteps ? `shadow ${n(v.shadowReward)} over ${v.shadowSteps} steps` : '',
    v.liveSteps ? `live ${n(v.liveReward)} over ${v.liveSteps} steps` : '',
    v.error ? `error: ${compactJson(v.error, 160)}` : '',
  ];
  return `- ${parts.filter(Boolean).join(' · ')}`;
}

export interface ImprovePromptInput {
  run: ReinforceRun;
  cfg: LiveConfig;
  runtime: LiveRuntime;
  version: number;
  champion: LivePolicyVersion | null;
  championNotes: string;
  window: EvaluationWindow;
  best: StepLine[];
  worst: StepLine[];
  lessons: string[];
  commands: HarnessCommands;
  /** rules whose reward code must be (re)generated in this cycle */
  regenerateRules: RewardRule[];
  rollingReward: number | null;
  /** first seq in the train snapshot (default: window.from) */
  trainFirstSeq?: number | null;
  /** instructions the user gave in the run thread, applied in this version (SPEC-PHASE3.md §10.1) */
  instructions?: readonly string[];
  /** §13.1.5: challengers in a row that did not beat the champion → exploration hint (0 / undefined = none) */
  consecutiveRejections?: number | null;
  /** §13.1.2: the prompt starts with what the previous attempt of this cycle failed on */
  previousAttempt?: PreviousAttempt | null;
  /** §14.2: the last environment rebuild failed (output tail) */
  buildFailure?: string | null;
  /** §15.1: the environment interface built in setup (null when the run has none) */
  environmentInterface?: EnvironmentInterfaceInfo | null;
  /** §21.2: the evidence measured right before this cycle (history + this run's own rounds) */
  evidence?: LiveEvidence | null;
  /** §22.2: the bets since the last review and the market checks on them (rendered by bets.ts; '' = none) */
  betsReview?: string | null;
  /** §21.2: the findings of the previous evidence — findings that moved by more than 10 points are listed first */
  previousFindings?: readonly string[] | null;
  /** §21.6: the history replay that judges this version — the holdout rounds and the champion's figures on them */
  historyReplay?: {
    /** history rounds the replay scores on (the holdout part the calibration-train table was not fitted on) */
    episodes: number;
    /** scored trades a version needs before its figures count */
    minTrades: number;
    /** the champion's figures on those rounds (null when it could not be replayed) */
    champion: NonNullable<LivePolicyVersion['historyReplay']> | null;
  } | null;
}

/** §21.6: the improve prompt's "How the run judges vN" — history replay figures and what counts. */
export function historyReplaySection(version: number, champion: LivePolicyVersion | null, hr: ImprovePromptInput['historyReplay'], commands: HarnessCommands): string {
  if (!hr) return '';
  const rounds = hr.episodes > 0 ? `${hr.episodes} history round${hr.episodes === 1 ? '' : 's'}` : 'the holdout rounds of the history';
  const lines = [
    `# How the run judges v${version} (history replay)`,
    `The run judges v${version} on ${rounds} it has never fitted its calibration on (the policy reads the train-only table during the replay) — expect few trades per round; what counts is the return per round and the win rate at the prices paid. One scored trade per round (the first "traded": true decision; later ones count as extra trades); a win earns 1/price − 1 per $, a loss −1. Orders fill the adapter's FILL_DELAY_SECONDS later at the price then (too late in the round → not filled); a "traded": true SELL decision (action "SELL") while the position is open sells it at the bid then — bid × shares − 1 per $ instead of waiting for settlement — and ends the round (a SELL is never a buy). v${version} needs at least ${hr.minTrades} scored trades and a better return per round than the champion to be promoted.`,
  ];
  if (hr.champion) lines.push(`Champion ${champion ? `v${champion.version}` : ''} on those rounds: ${historyReplayLine(hr.champion)}.`);
  else lines.push('The champion could not be replayed on the history (its figures are missing) — your version is judged on its own return per round.');
  if (commands.historyReplay) lines.push(`Replay on history: \`${commands.historyReplay(version)}\` — run it before you finish and quote its returnPerEpisode, trades and winPct in NOTES.md.`);
  return lines.join('\n');
}

export function buildImprovePrompt(input: ImprovePromptInput): string {
  const { cfg, runtime, version, champion, window, commands } = input;
  const rel = liveRelPaths(runtime, cfg.policyDir);
  const iface = input.environmentInterface ?? null;
  const dir = rel.policyDir(version);
  const trainFrom = input.trainFirstSeq ?? window.from;
  const trainTo = window.holdoutStart - 1;
  const delay = effectiveRewardDelay(input.run, cfg);
  const versions = (input.run.live?.versions ?? []).filter((v) => v.status !== 'building');
  const instructions = (input.instructions ?? []).map((t) => t.trim()).filter(Boolean);
  const hint = explorationHint(input.consecutiveRejections ?? 0);
  const championSignals = champion?.signalSummary?.length ? formatSignalSummary(champion.signalSummary) : '';
  const tasks = [
    `Create \`${rel.policyEntry(version)}\` in \`${dir}/\` right away with write_file — copy the champion folder${champion ? ` (\`${champion.path}\`)` : ''} and improve it, or start fresh with a better approach. Never modify existing version folders. The cycle fails if the file is missing when you stop.${cfg.actionMode === 'live' ? ' In live mode the policy executes its decisions through the API itself (see the harness contract).' : ''}`,
    ...(instructions.length
      ? [`Apply what the user asked (section "The user asked") in v${version}. It takes priority over your own ideas, as long as the harness contract and the reward rules stay intact; mention in NOTES.md how you applied it.`]
      : []),
    ...(hint ? [`${hint} (section "Exploration").`] : []),
    `${policyKindText(cfg)}`,
    `Use ONLY \`${rel.trainObservations}\` (seq ${trainFrom}–${trainTo}) for analysis and training. Observations from seq ${window.holdoutStart} on are held out to judge your policy fairly — do not read them.`,
    `Iterate: measure with \`${commands.replay(version)}\` and compare with the champion (\`${commands.replay(champion?.version ?? 1)}\`) until yours clearly earns more reward per step on the train data, or your step budget runs out. The replay result reports \`trades\` (decisions marked traded) and \`explained\` (decisions carrying reasoning + signals) — a version that never trades or does not explain itself is not an improvement.`,
    ...(input.historyReplay && commands.historyReplay
      ? [
          `Judge yourself the way the run does (section "How the run judges v${version}"): \`${commands.historyReplay(version)}\` replays v${version} on the ${input.historyReplay.episodes > 0 ? `${input.historyReplay.episodes} ` : ''}holdout history rounds — its \`returnPerEpisode\` must beat the champion's and it needs at least ${input.historyReplay.minTrades} scored trades; a version with 0 trades on those rounds is dead.`,
        ]
      : []),
    `Change one or two things at a time — a preset value, one signal, the entry window — and write in NOTES.md what you expect to improve and why. The run then tests v${version} on recorded data${cfg.episodeSeconds ? ` covering at least ${EVALUATION_EPISODES} rounds` : ''} and, when it looks better, next to the champion${cfg.episodeSeconds ? ` for about ${EVALUATION_EPISODES} live rounds` : ''} before it takes over; small, testable steps learn faster than rewrites.`,
    ...(input.evidence?.adapterOk
      ? [
          `Tune the presets in params.json TOWARD the evidence (section "What the data says now") — ONE change per cycle: min_edge, the entry window (as fractions of the round), the size. Add a rule for a new signal only when its lift is ≥ ${EVIDENCE_RULE_MIN_LIFT} points with n ≥ ${EVIDENCE_MIN_CELL_N} in the calibration, and say in NOTES.md WHICH number moved you (quote the finding).`,
        ]
      : []),
    `Keep \`reasoning\`, \`signals\` and \`traded\` on every act() return and the SIGNAL_WEIGHTS / THRESHOLDS place at the top of the policy file — update them to the values v${version} really uses.`,
    `Write \`${rel.notes(version)}\`: first line \`# Approach: <short name>\`, then what you changed versus the champion and why, the replay numbers, and at the end the \`\`\`signals block listing the signals v${version} trades on in order of importance (see "Signal summary").`,
    'Stop every process you started. Do not commit, reset or switch git branches.',
    'Finish with a short report: approach, train replay reward of your version vs the champion, what you deliberately did not do (with the reason), and the ```signals block.',
  ];
  if (input.regenerateRules.length && cfg.rewardMode !== 'judge') {
    tasks.unshift(
      `The reward rules changed. Update \`${rel.reward}\` and \`${rel.rewardTest}\` for these rules first and make the reward tests pass (\`${commands.rewardTest}\`):\n${describeRules(input.regenerateRules)}`,
    );
  }
  return [
    previousAttemptSection(input.previousAttempt),
    `You are improving the policy of a LIVE reinforcement run (Somnus AI DevTool Reinforce · Live). Work autonomously — nobody will answer questions. Build policy version ${version}.`,
    missionSection(cfg),
    `# Objective\n${objectiveLine(cfg.objective, 3000)}`,
    instructions.length
      ? `# The user asked\n${instructions.map((t) => `- ${clipText(t, 2000)}`).join('\n')}`
      : '',
    hint ? `# Exploration\n${hint}` : '',
    buildFailureSection(input.buildFailure),
    `# Data\n${describeFeed(cfg)}.`,
    dataSourcesSection(cfg),
    `# Rewards\n${describeRules(cfg.rewardRules)}\nReward delay ${delay} step(s)${cfg.rewardDelayAuto !== false && input.run.autopilotState?.declaredRewardDelay ? ' (declared by the reward module)' : ''}. Reward code: \`${rel.reward}\`.${
      input.run.live?.rewardAudit?.verdict === 'degenerate' ? `\nReward audit: ${clipText(input.run.live.rewardAudit.note, 400)}` : ''
    }`,
    `# Versions so far\n${versions.length ? versions.map(versionLine).join('\n') : '(none)'}\nCurrent rolling reward of the champion: ${input.rollingReward ?? 'n/a'}.`,
    champion
      ? `# Champion v${champion.version} (\`${champion.path}\`)\n${input.championNotes.trim() ? clipText(input.championNotes.trim(), 4000) : '(no NOTES.md)'}`
      : '',
    championSignals ? `# Champion v${champion!.version} currently trades on (most important first)\n${championSignals}` : '',
    input.best.length ? `# Best rewarded steps (train window)\n${input.best.map(stepLine).join('\n')}` : '',
    input.worst.length ? `# Worst rewarded steps (train window)\n${input.worst.map(stepLine).join('\n')}` : '',
    input.betsReview ?? '',
    historyReplaySection(version, champion, input.historyReplay ?? null, commands),
    evidenceNowSection(input.evidence ?? null, input.previousFindings ?? null, champion, runtime, cfg),
    `# Lessons learned\n${input.lessons.length ? input.lessons.slice(-25).map((l) => `- ${l}`).join('\n') : '(none yet)'}`,
    environmentSection(input.run),
    environmentInterfaceSection(iface, runtime),
    projectRulesSection(runtime, cfg, iface),
    contractText(runtime, cfg, commands, input.run, iface),
    `# Signal summary (what the policy believes matters)\n${signalSummaryRequirement(rel.notes(version))}`,
    `# Your tasks\n${tasks.map((t, i) => `${i + 1}. ${t}`).join('\n')}`,
  ]
    .filter(Boolean)
    .join('\n\n');
}

// ───────────────────────────── history & evidence (SPEC-PHASE3.md §21.2) ─────────────────────────────

/** A signal needs this lift (percentage points) with this many episodes in a cell before a rule may be added for it. */
export const EVIDENCE_RULE_MIN_LIFT = 5;
export const EVIDENCE_MIN_CELL_N = 30;
const EVIDENCE_CHANGED_POINTS = 10;

/** One history source as the adapter prompt shows it: the user's note, a listing and the head of one file. */
export interface HistorySourceInfo {
  id: string;
  /** absolute path */
  path: string;
  note: string | null;
  /** true when the path exists */
  exists: boolean;
  /** entries of a folder (first ~40, folders with a trailing slash) or [] for a file */
  listing: string[];
  /** the file whose head is shown (relative to the source path, or the file itself) */
  headFile: string | null;
  /** the first lines / bytes of that file */
  head: string;
}

export interface HistoryAdapterPromptInput {
  run: ReinforceRun;
  cfg: LiveConfig;
  runtime: LiveRuntime;
  /** rendered evidence command the builder verifies with (null when it cannot be rendered) */
  evidenceCommand: string | null;
  history: HistorySourceInfo[];
  /** up to 3 live observations as the feed delivers them */
  samples: unknown[];
  /** the adapter already exists (hand-written, or an earlier attempt): fix it, do not start over */
  existing: boolean;
  /** why the last evidence run found the adapter not working (adapterDetail / error), if it ran */
  problem?: string | null;
  previousAttempt?: PreviousAttempt | null;
  environmentInterface?: EnvironmentInterfaceInfo | null;
}

/** The adapter contract, per runtime, as code the builder copies the shape of. */
function historyAdapterContract(runtime: LiveRuntime): string {
  return runtime === 'python'
    ? [
        '```python',
        '# .localclaude/live/history_adapter.py — stdlib only (json, csv, os, glob, datetime); never imports a policy',
        'SIDES = ["Up", "Down"]        # the choosable actions = the possible outcomes (any strings, in this order)',
        'EPISODE_SECONDS = 300         # or None when episodes have no fixed length',
        'FILL_DELAY_SECONDS = 2        # OPTIONAL — seconds between an order and its fill (e.g. the desk\'s fill delay); default 0. The history',
        '                              # replay fills a decision at the row this much later, at that row\'s price; too late in the episode → not filled',
        '',
        'def history_episodes(path):   # a history source (folder or file) → iterator of episodes',
        '    yield {"id": "...", "source": "july", "outcome": "Up", "rows": [row, ...]}   # outcome None when unknown',
        '',
        'def live_row(observation):          # one live observation (as the feed delivers it) → row, or None when it carries no usable tick',
        'def live_episode_id(observation):   # the episode this observation belongs to (e.g. the market slug) or None',
        'def live_outcome(observation):      # the outcome an observation REVEALS for a past episode: (episode_id, outcome) or None',
        '                                    # (e.g. the newest settled round in the state\'s `rounds` list; the desk\'s `trades[].outcome`)',
        '',
        'row = {"elapsed": 173.1,                       # seconds into the episode',
        '       "signals": {"chg_pct": 0.021, "twap_pct": 0.0132, "taker_buy_pct": 61},   # numbers only, any names',
        '       "price": {"Up": 0.64, "Down": 0.37},    # price per $1 payout of each side right now (what you would pay); entries may be None',
        '       "bid": {"Up": 0.63, "Down": 0.36}}      # OPTIONAL — the best bid of each side (what a held side SELLS for), when the data has it',
        '',
        'def synthetic_observation(episode, row, revealed, position=None):   # OPTIONAL — enables the history replay (how versions are judged)',
        '    """An observation shaped like the LIVE feed\'s, built from one history row: `episode` is the episode dict',
        '    (id, source, outcome, rows), `row` the current row, `revealed` a list of (episode_id, outcome) of episodes',
        '    that ended before this moment (so the observation can carry the settled results the live feed would show).',
        '    `position` is None when flat, else the position the replay holds after a filled buy: {"side", "paid", "shares",',
        '    "cost": 1.0, "filledElapsed", "markBid"} — show it where the live feed shows open positions (so a policy can',
        '    learn to SELL early). Return None when the source cannot be made to look like the live feed."""',
        '    # put row["elapsed"], the raw signal values and the prices where live_row() reads them; NEVER episode["outcome"]',
        '```',
      ].join('\n')
    : [
        '```js',
        '// .localclaude/live/history_adapter.mjs — node built-ins only (fs, path); never imports a policy',
        "export const SIDES = ['Up', 'Down'];   // the choosable actions = the possible outcomes (any strings, in this order)",
        'export const EPISODE_SECONDS = 300;    // or null when episodes have no fixed length',
        "export const FILL_DELAY_SECONDS = 2;   // OPTIONAL — seconds between an order and its fill (e.g. the desk's fill delay); default 0. The",
        "                                       // history replay fills a decision at the row this much later, at that row's price; too late → not filled",
        '',
        'export async function* historyEpisodes(source) {   // a history source (folder or file) → episodes',
        "  yield { id: '...', source: 'july', outcome: 'Up', rows: [row, ...] };   // outcome null when unknown",
        '}',
        'export function liveRow(observation) {}         // one live observation (as the feed delivers it) → row, or null when it carries no usable tick',
        'export function liveEpisodeId(observation) {}   // the episode this observation belongs to (e.g. the market slug) or null',
        "export function liveOutcome(observation) {}     // the outcome an observation REVEALS for a past episode: [episodeId, outcome] or null",
        "                                                // (e.g. the newest settled round in the state's `rounds` list; the desk's `trades[].outcome`)",
        '',
        'const row = { elapsed: 173.1,                               // seconds into the episode',
        '              signals: { chg_pct: 0.021, twap_pct: 0.0132, taker_buy_pct: 61 },   // numbers only, any names',
        '              price: { Up: 0.64, Down: 0.37 },             // price per $1 payout of each side right now (what you would pay); entries may be null',
        '              bid: { Up: 0.63, Down: 0.36 } };             // OPTIONAL — the best bid of each side (what a held side SELLS for), when the data has it',
        '',
        'export function syntheticObservation(episode, row, revealed, position) {}   // OPTIONAL — enables the history replay (how versions are judged):',
        '  // an observation shaped like the LIVE feed\'s, built from one history row: `episode` = { id, source, outcome, rows },',
        '  // `row` the current row, `revealed` = [[episodeId, outcome], …] of episodes that ended before this moment (so the',
        '  // observation can carry the settled results the live feed would show), `position` null when flat, else the position the',
        '  // replay holds after a filled buy { side, paid, shares, cost: 1, filledElapsed, markBid } — show it where the live feed',
        '  // shows open positions (so a policy can learn to SELL early; declare all four parameters, no default value). Return',
        '  // null when the source cannot be made to look like the live feed. Put row.elapsed, the raw signal values and the prices',
        '  // where liveRow() reads them; NEVER episode.outcome.',
        '```',
      ].join('\n');
}

function historySourceSection(h: HistorySourceInfo): string {
  const lines = [`## ${h.id} — \`${h.path}\`${h.exists ? '' : ' (DOES NOT EXIST — report it, do not invent data)'}`];
  if (h.note?.trim()) lines.push(`What it holds (the user's words): ${clipText(h.note.trim(), 800)}`);
  if (h.listing.length) lines.push(`Contents: ${h.listing.join(', ')}`);
  if (h.headFile && h.head.trim()) lines.push(`Head of \`${h.headFile}\`:`, '```', clipText(h.head.replace(/```/g, "'''"), 3000), '```');
  return lines.join('\n');
}

/**
 * SPEC-PHASE3.md §21.2 — the setup stage "history & evidence": the builder writes the history adapter that turns the
 * user's old episodes and the live observations into one row shape, so the run can measure where the edge is.
 */
export function buildHistoryAdapterPrompt(input: HistoryAdapterPromptInput): string {
  const { cfg, runtime } = input;
  const rel = liveRelPaths(runtime, cfg.policyDir);
  const py = runtime === 'python';
  const iface = input.environmentInterface ?? null;
  const tasks = [
    `Read the history sources below (their notes, listings and file heads — open more files with read_file when the shape is unclear) and the sample observations, and work out: what one EPISODE is (a round, a market, a bet), how long it lasts, which field says how far into it a row is (or how to compute it from timestamps), which numeric fields can be SIGNALS, what the PRICE of each side was at that moment (per $1 of payout — convert from cents or percent when needed), and where the OUTCOME is stated.`,
    `${input.existing ? `Fix \`${rel.historyAdapter}\`` : `Write \`${rel.historyAdapter}\``} with exactly the contract above: \`SIDES\`, \`EPISODE_SECONDS\`, \`${py ? 'history_episodes(path)' : 'historyEpisodes(source)'}\`, \`${py ? 'live_row' : 'liveRow'}(observation)\`, \`${py ? 'live_episode_id' : 'liveEpisodeId'}(observation)\`, \`${py ? 'live_outcome' : 'liveOutcome'}(observation)\`. Use the SAME signal names for history rows and live rows (the live feed and the history may spell fields differently — map them). Skip rows and episodes you cannot read instead of guessing; an episode without a known outcome gets outcome ${py ? 'None' : 'null'}. Read files lazily (iterate, do not load a whole folder into memory).`,
    `${py ? 'live_outcome' : 'liveOutcome'} returns the outcome an observation REVEALS for an EARLIER episode (for example the newest finished round in a list of settled rounds, or a trade whose result is now known) — never the outcome of the episode the observation itself belongs to.`,
    `Also write \`${py ? 'synthetic_observation(episode, row, revealed)' : 'syntheticObservation(episode, row, revealed)'}\` whenever the history rows carry what the live feed carries (the time into the round, the signal values, the prices): it builds an observation shaped EXACTLY like the sample observations from one history row, with the settled results of earlier episodes (\`revealed\`) where the live feed lists them — so \`${py ? 'live_row' : 'liveRow'}(synthetic_observation(...))\` gives back the row. The run replays every policy version on hundreds of old rounds through it (that is how versions are judged); without it the run can only judge on a few live rounds. Return ${py ? 'None' : 'null'} when the history really cannot look like the live feed, and never put the episode's own outcome into the observation.`,
    `Make the replay realistic: declare \`FILL_DELAY_SECONDS\` when the live environment fills an order some seconds after the request (read it from the docs or the config the feed shows, e.g. a fill delay of 2000 ms → 2), put each side's best bid into \`row["bid"]\` when the data has bids (what a held position sells for), and give \`${py ? 'synthetic_observation' : 'syntheticObservation'}\` the 4th parameter \`position\` (${py ? 'None' : 'null'} when flat): show it where the live feed shows an open position (its positions list and account) — that is how a policy learns when to SELL early.`,
    `Run the evidence measurement${input.evidenceCommand ? `: \`${input.evidenceCommand}\`` : ''} until its last line says \`"adapterOk": true\` and \`"findings"\` lists what the data says; read \`adapterDetail\` when it does not (it names the function that failed and the first error).`,
    'Do not write a policy, a reward or a feed in this step. Do not commit or switch git branches. Finish with a short report: what an episode is in this data, the signal names and price fields you mapped, how many episodes the evidence measured, and what you deliberately left out.',
  ];
  return [
    previousAttemptSection(input.previousAttempt),
    'You are preparing a LIVE reinforcement run (Somnus AI DevTool Reinforce · Live) in this project folder. Before any policy is written, the run MEASURES where the edge is — in the user\'s old episodes and in its own observations — and for that it needs one small ADAPTER that turns both into the same row shape. Work autonomously — nobody will answer questions. Act with tool calls: create the file early with write_file and improve it afterwards — this stage fails if it is missing when you stop.',
    missionSection(cfg),
    `# Objective of the run\n${objectiveLine(cfg.objective, 3000)}`,
    `# The adapter contract (copy the shape exactly — the run imports these names)\n${historyAdapterContract(runtime)}`,
    input.history.length ? `# History sources\n${input.history.map(historySourceSection).join('\n\n')}` : '# History sources\n(none — the adapter only needs the live functions; history_episodes may yield nothing)',
    input.samples.length
      ? `# Sample live observations (as the feed delivers them — ${py ? 'live_row / live_episode_id / live_outcome' : 'liveRow / liveEpisodeId / liveOutcome'} receive exactly these)\n${input.samples.slice(0, 3).map((o) => `- ${compactJson(o, 1500)}`).join('\n')}`
      : '',
    input.existing
      ? `# Existing file\n\`${rel.historyAdapter}\` exists — read it and fix it, do not start over.${input.problem ? ` The last evidence run found: ${clipText(input.problem, 1200)}` : ''}`
      : '',
    environmentInterfaceSection(iface, runtime),
    `# Interpreter\n${py ? 'Python — stdlib only (json, csv, os, glob, datetime); no installs.' : 'Node.js — built-in modules only (fs, path); no npm packages.'} Run scripts with run_command from the project folder.`,
    integrityLines(runtime, cfg).join('\n'),
    `# Your tasks\n${tasks.map((t, i) => `${i + 1}. ${t}`).join('\n')}`,
  ]
    .filter(Boolean)
    .join('\n\n');
}

export function historyAdapterInterfaceSummary(runtime: LiveRuntime): string {
  return runtime === 'python'
    ? '`SIDES`, `EPISODE_SECONDS`, `history_episodes(path)` yielding `{"id","source","outcome","rows"}`, `live_row(observation)`, `live_episode_id(observation)` and `live_outcome(observation)` → `(episode_id, outcome)` or None (rows: `{"elapsed","signals","price"}`, optional `"bid"`); optional `FILL_DELAY_SECONDS` and `synthetic_observation(episode, row, revealed, position=None)` → an observation shaped like the live feed\'s (or None) for the history replay'
    : '`SIDES`, `EPISODE_SECONDS`, `historyEpisodes(source)` yielding `{ id, source, outcome, rows }`, `liveRow(observation)`, `liveEpisodeId(observation)` and `liveOutcome(observation)` → `[episodeId, outcome]` or null (rows: `{ elapsed, signals, price }`, optional `bid`); optional `FILL_DELAY_SECONDS` and `syntheticObservation(episode, row, revealed, position)` → an observation shaped like the live feed\'s (or null) for the history replay';
}

/** §21.6: true when an adapter's source defines the optional synthetic_observation / syntheticObservation. */
export function adapterHasSyntheticObservation(source: string, runtime: LiveRuntime): boolean {
  return runtime === 'python'
    ? /^\s*(?:async\s+)?def\s+synthetic_observation\s*\(/m.test(source)
    : /^\s*export\s+(?:(?:async\s+)?function\s*\*?\s*|(?:const|let|var)\s+)(?:syntheticObservation|synthetic_observation)\b/m.test(source) ||
        /^\s*export\s*\{[^}]*\b(?:syntheticObservation|synthetic_observation)\b[^}]*\}/m.test(source);
}

/** Follow-up message in the same builder session when the evidence run found the adapter not working. */
export function buildAdapterFixNudge(detail: string, adapterPath: string, evidenceCommand: string | null): string {
  return `The evidence run found the history adapter not working: ${clipText(detail.trim() || 'it produced no row with an outcome', 1500)}. Fix the cause in \`${adapterPath}\` (the field names, the episode boundaries, the outcome lookup) — do not fake rows or outcomes — then run the evidence again${evidenceCommand ? ` (\`${evidenceCommand}\`)` : ''} until its last line says "adapterOk": true, and report what was wrong.`;
}

/** The helper API every policy may use (engine-owned modules next to calibration.json), per runtime. */
function evidenceHelperLines(runtime: LiveRuntime, cfg: LiveConfig): string[] {
  const rel = liveRelPaths(runtime, cfg.policyDir);
  const py = runtime === 'python';
  return [
    `Helper modules the run keeps next to the calibration (engine-owned — restored after every builder session, never edit them): \`${rel.calibrationLib}\` and \`${rel.featuresLib}\`.`,
    py
      ? [
          '```python',
          '# in a policy — the live folder is passed as LOCALCLAUDE_LIVE_DIR',
          'import os, sys',
          'sys.path.insert(0, os.environ["LOCALCLAUDE_LIVE_DIR"])',
          'import lc_calibration as C, lc_features as F',
          'est = C.estimate(elapsed, {"chg_pct": chg_pct, "taker_buy_pct": taker_buy_pct}, price_of_side={"Up": up_price, "Down": down_price})',
          '# → {"p": 0.73, "n": 410, "cell": "chg_pct:2|3", "edge": 0.09, "side": "Up"}   (edge = p − price; side = the better side when none is given)',
          'edge = est["edge"]            # trade only when edge is not None and edge >= self.params["min_edge"]',
          'frac = F.elapsed_frac(elapsed, EPISODE_SECONDS)   # entry window as FRACTIONS: self.params["entry_window"] = [0.5, 0.9]',
          'z = F.zscore(window_values, x); r = F.Rolling(60); r.push(x); r.zscore(); r.pct_rank(); r.slope()',
          '# C.load() → the table (None when not measured yet); C.confidence(est["n"]) → 0…1 for sizing',
          '```',
        ].join('\n')
      : [
          '```js',
          '// in a policy — the live folder is passed as LOCALCLAUDE_LIVE_DIR',
          "import path from 'node:path';",
          "import { pathToFileURL } from 'node:url';",
          "const C = await import(pathToFileURL(path.join(process.env.LOCALCLAUDE_LIVE_DIR, 'lc_calibration.mjs')).href);",
          "const F = await import(pathToFileURL(path.join(process.env.LOCALCLAUDE_LIVE_DIR, 'lc_features.mjs')).href);",
          'const est = C.estimate(elapsed, { chg_pct, taker_buy_pct }, { Up: upPrice, Down: downPrice });',
          "// → { p: 0.73, n: 410, cell: 'chg_pct:2|3', edge: 0.09, side: 'Up' }   (edge = p − price; side = the better side when none is given)",
          'const edge = est.edge;        // trade only when edge !== null && edge >= policy.params.min_edge',
          'const frac = F.elapsed_frac(elapsed, EPISODE_SECONDS); // entry window as FRACTIONS: params.entry_window = [0.5, 0.9]',
          'const z = F.zscore(windowValues, x); const r = new F.Rolling(60); r.push(x); r.zscore(); r.pct_rank(); r.slope();',
          '// C.load() → the table (null when not measured yet); C.confidence(est.n) → 0…1 for sizing',
          '```',
        ].join('\n'),
    `RULE: compute \`p = estimate(...)\` from the calibration and act on \`edge = p − price >= params["min_edge"]\`; keep \`min_edge\`, the entry window as elapsed FRACTIONS of the round and the sizes in params.json. Never compare a raw signal with an absolute constant (no \`chg_pct > 0.02\`): thresholds are edges, percentiles or z-scores, and the calibration table is refreshed from the run's own rounds every improvement cycle.`,
  ];
}

function formatEvidenceSources(ev: LiveEvidence): string {
  return ev.sources.map((s) => `${s.id} (${s.episodes} episode${s.episodes === 1 ? '' : 's'})`).join(' and ');
}

function formatRankedSignals(ev: LiveEvidence): string {
  const ranked = ev.signals.filter((s) => s.name).slice(0, 12);
  return ranked.length ? ranked.map((s) => `${s.name} ${s.lift.toFixed(1)} pp`).join(', ') : '(none measured yet)';
}

/** §21.2: the setup prompt's "What the data says" — findings, the ranking, the helper API and the edge rule. */
export function evidenceSetupSection(ev: LiveEvidence | null, runtime: LiveRuntime, cfg: LiveConfig): string {
  if (!ev || !ev.adapterOk) return '';
  const rel = liveRelPaths(runtime, cfg.policyDir);
  return [
    `# What the data says (measured by the run from ${formatEvidenceSources(ev)})`,
    ev.findings.length ? ev.findings.map((f) => `- ${f}`).join('\n') : '- (nothing measurable yet)',
    `Signals ranked by lift (max |win rate − 50| over cells with n ≥ ${EVIDENCE_MIN_CELL_N}): ${formatRankedSignals(ev)}.`,
    `Full tables: \`${ev.reportPath}\`; the calibration the policy reads: \`${ev.calibrationPath}\` (signal cells by elapsed bucket × |value| bin → win rate; price cells → how often a side priced like that won). The adapter that maps observations to rows: \`${rel.historyAdapter}\` (its \`${runtime === 'python' ? 'live_row' : 'liveRow'}\` gives the signal names the calibration knows).`,
    ...evidenceHelperLines(runtime, cfg),
  ].join('\n');
}

const NUMBER_RE = /-?\d+(?:\.\d+)?/g;
const POINTS_RE = /(-?\d+(?:\.\d+)?)(?:–(-?\d+(?:\.\d+)?))? %|EV ([+-]?\d+\.\d+)(?:…([+-]?\d+\.\d+))?/g;
const FINDING_KEY_CHARS = 40;

/** The "shape" two evidence runs compare a finding by: its first characters with the numbers blanked. */
function findingKey(text: string): string {
  return text.replace(NUMBER_RE, '#').replace(/\s+/g, ' ').trim().slice(0, FINDING_KEY_CHARS);
}

/** The numbers of a finding that are measured in points: win rates in % and EVs per $ (× 100), in order. */
function findingPoints(text: string): number[] {
  const out: number[] = [];
  for (const m of text.matchAll(POINTS_RE)) {
    if (m[1] !== undefined) {
      out.push(Number(m[1]));
      if (m[2] !== undefined) out.push(Number(m[2]));
    } else if (m[3] !== undefined) {
      out.push(Number(m[3]) * 100);
      if (m[4] !== undefined) out.push(Number(m[4]) * 100);
    }
  }
  return out;
}

/**
 * §21.2: the findings that are new since the previous evidence, or whose win rates / EVs moved by more than 10 points
 * (compared with the previous finding of the same shape). Empty without a previous evidence — then nothing was
 * "noticed", the whole list is simply new.
 */
export function changedFindings(current: readonly string[], previous: readonly string[] | null | undefined): string[] {
  if (!previous || !previous.length) return [];
  const before = new Map<string, number[][]>();
  for (const f of previous) {
    const key = findingKey(f);
    if (!before.has(key)) before.set(key, []);
    before.get(key)!.push(findingPoints(f));
  }
  const out: string[] = [];
  for (const f of current) {
    const earlier = before.get(findingKey(f));
    if (!earlier) {
      out.push(f);
      continue;
    }
    const points = findingPoints(f);
    const moved = earlier.every((old) => {
      const n = Math.min(old.length, points.length);
      for (let i = 0; i < n; i++) if (Math.abs(old[i] - points[i]) > EVIDENCE_CHANGED_POINTS) return true;
      return false;
    });
    if (moved) out.push(f);
  }
  return out;
}

/** §21.2: signals the evidence ranks (lift ≥ 5) that the champion's signal summary does not mention. */
export function unusedEvidenceSignals(ev: LiveEvidence | null | undefined, champion: LivePolicyVersion | null | undefined): string[] {
  if (!ev) return [];
  const used = (champion?.signalSummary ?? []).map((s) => s.name.toLowerCase());
  return ev.signals
    .filter((s) => s.lift >= EVIDENCE_RULE_MIN_LIFT)
    .map((s) => s.name)
    .filter((name) => {
      const low = name.toLowerCase();
      return !used.some((u) => u === low || u.includes(low) || low.includes(u));
    });
}

/** §21.2: the improvement prompt's "What the data says now". */
export function evidenceNowSection(
  ev: LiveEvidence | null,
  previousFindings: readonly string[] | null,
  champion: LivePolicyVersion | null,
  runtime: LiveRuntime,
  cfg: LiveConfig,
): string {
  if (!ev || !ev.adapterOk) return '';
  const changed = changedFindings(ev.findings, previousFindings);
  const rest = ev.findings.filter((f) => !changed.includes(f));
  const unused = unusedEvidenceSignals(ev, champion);
  const lines = [`# What the data says now (measured from ${formatEvidenceSources(ev)} right before this cycle)`];
  if (changed.length) lines.push(`The run noticed (changed by more than ${EVIDENCE_CHANGED_POINTS} points since the last evidence):`, ...changed.map((f) => `- ${f}`));
  if (rest.length) lines.push(changed.length ? 'Unchanged:' : '', ...rest.map((f) => `- ${f}`));
  if (!ev.findings.length) lines.push('- (nothing measurable yet)');
  lines.push(`Signals ranked by lift: ${formatRankedSignals(ev)}.`);
  if (unused.length) lines.push(`Signals with evidence the champion does not use: ${unused.join(', ')}.`);
  lines.push(`Full tables: \`${ev.reportPath}\`; the calibration (refreshed now): \`${ev.calibrationPath}\`.`);
  lines.push(...evidenceHelperLines(runtime, cfg));
  return lines.filter(Boolean).join('\n');
}

// ───────────────────────────── reflection ─────────────────────────────

export const LIVE_REFLECTION_SCHEMA = {
  type: 'object',
  properties: {
    learnings: { type: 'array', items: { type: 'string' }, maxItems: 5 },
    general: { type: 'array', items: { type: 'boolean' }, maxItems: 5 },
  },
  required: ['learnings', 'general'],
} as const;

export function buildLiveReflectionPrompt(input: {
  cfg: LiveConfig;
  version: LivePolicyVersion;
  champion: LivePolicyVersion | null;
  decision: string;
  reason: string;
  notes: string;
  lessons: readonly string[];
}): PromptPair {
  const system = [
    'You extract lessons from one policy-improvement cycle of a live reinforcement-learning loop so later cycles earn more reward.',
    'Write at most 5 short, concrete, reusable lessons (one sentence each) about what helps or hurts the reward on this data — e.g. "Momentum over the last 3 observations predicts direction better than a single-step difference." Skip vague or obvious statements.',
    'For each lesson set general=true only if it is useful for other projects too.',
    'Reply with JSON only: {"learnings": ["..."], "general": [true, false]}.',
  ].join('\n');
  const n = (x: number | null) => (x === null ? 'n/a' : String(Math.round(x * 10000) / 10000));
  const v = input.version;
  const user = [
    `# Objective\n${clipText(input.cfg.objective, 2000)}`,
    `# Rewards\n${describeRules(input.cfg.rewardRules)}`,
    `# Candidate v${v.version}${v.approach ? ` — ${v.approach}` : ''}\n${input.notes.trim() ? clipText(input.notes.trim(), 3000) : '(no notes)'}`,
    input.champion ? `# Champion v${input.champion.version}${input.champion.approach ? ` — ${input.champion.approach}` : ''}` : '',
    `# Outcome\n${input.decision}: ${input.reason}\nHoldout replay: candidate ${n(v.replayReward)} vs champion ${n(v.baselineReplayReward)}.${v.shadowSteps ? ` Shadow: ${n(v.shadowReward)} over ${v.shadowSteps} live steps.` : ''}${v.error ? `\nError: ${clipText(v.error, 800)}` : ''}`,
    `# Lessons already known (do not repeat)\n${input.lessons.length ? input.lessons.slice(-30).map((l) => `- ${l}`).join('\n') : '(none)'}`,
  ]
    .filter(Boolean)
    .join('\n\n');
  return { system, user };
}

// ───────────────────────────── judge (judge / hybrid reward modes) ─────────────────────────────

export function judgeStepSchema(ruleIds: readonly string[]): Record<string, unknown> {
  const properties: Record<string, unknown> = {};
  for (const id of ruleIds) properties[id] = { type: 'number', minimum: 0, maximum: 1 };
  return {
    type: 'object',
    properties: {
      scores: { type: 'object', properties, required: [...ruleIds] },
      reason: { type: 'string' },
    },
    required: ['scores', 'reason'],
  };
}

export function buildJudgeStepPrompt(input: {
  cfg: LiveConfig;
  rules: readonly RewardRule[];
  history: readonly { seq: number; observation: unknown; action: unknown }[];
  t: number;
}): PromptPair {
  const system = [
    'You score one decision of an automated policy against reward rules defined by the user.',
    'For every rule give a magnitude from 0 (the rule did not apply at all) to 1 (it fully applied). Judge only from the observations and actions shown; the later observations show the outcome.',
    `Reply with JSON only: {"scores": {${input.rules.map((r) => `"${r.id}": 0-1`).join(', ')}}, "reason": "..."}.`,
  ].join('\n');
  const step = input.history[input.t];
  const before = input.history.slice(Math.max(0, input.t - 5), input.t);
  const after = input.history.slice(input.t + 1);
  const user = [
    `# Objective of the policy\n${clipText(input.cfg.objective, 1500)}`,
    `# Rules to score\n${input.rules.map((r) => `- "${r.id}" (${r.sign === '+' ? 'reward' : 'penalty'}): ${r.description}`).join('\n')}`,
    before.length ? `# Earlier steps\n${before.map((h) => `- #${h.seq} observation ${compactJson(h.observation, 400)} · action ${compactJson(h.action, 150)}`).join('\n')}` : '',
    `# The decision to score (#${step?.seq})\nobservation: ${compactJson(step?.observation, 1500)}\naction: ${compactJson(step?.action, 600)}`,
    after.length ? `# What happened next\n${after.map((h) => `- #${h.seq} observation ${compactJson(h.observation, 600)}`).join('\n')}` : '',
  ]
    .filter(Boolean)
    .join('\n\n');
  return { system, user };
}
