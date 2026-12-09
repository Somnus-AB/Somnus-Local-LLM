import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type { GlobalSettings, PermissionMode, ServerEvent, Session } from '../../src/shared/protocol';
import type { LiveConfig, LivePolicyVersion, ReinforceConfig, ReinforceRun } from '../../src/shared/reinforce';
import type { RunThreadEntry } from '../../src/shared/reinforceThread';
import type { RunOutcome } from '../../src/server/agent/types';
import type { OllamaChatRequest, OllamaClient } from '../../src/server/ollama/types';
import { defaultSettings } from '../../src/server/config';
import { Git } from '../../src/server/reinforce/git';
import { createLiveController, initialLiveRunState, type LiveController, type LiveControllerOptions, type LiveDeps } from '../../src/server/reinforce/live';
import { JsonLineChild, REFERENCE_REWARD_MARKER, activeHarnessPids, renderReferenceReward } from '../../src/server/reinforce/live/harness';
import { liveLayout } from '../../src/server/reinforce/live/paths';
import { buildMissionPrompt } from '../../src/server/reinforce/live/mission';
import { buildAdapterFixNudge, buildHistoryAdapterPrompt, changedFindings, evidenceSetupSection, unusedEvidenceSignals } from '../../src/server/reinforce/live/prompts';
import { buildRunBrief } from '../../src/server/reinforce/operator';
import { historyAdapterSource, liveObservationLines, writeSyntheticHistory } from './live-evidence-fixtures';
import { rewardTestSource, writeFile } from './live-fixtures';

/**
 * SPEC-PHASE3.md §21.2 with the real Node harness and a fake builder: the setup stage "history & evidence" (the
 * builder writes the adapter, the run measures the evidence, drafts the mission on it, writes the reference reward and
 * hands the findings to every builder), the live start of a run set up earlier (a hand-written adapter is reused, a
 * blind reward is replaced without a builder), an adapter that exists but fails (fixed, not rewritten), and the
 * improvement cycle's fresh evidence.
 */

interface BuilderCall {
  sessionId: string;
  text: string;
  opts: { maxAgentTurns?: number; permissionMode?: PermissionMode } | undefined;
  title: string;
  iteration: number;
}

let tmp: string;
let ws: string;
let dataDir: string;
let git: Git;
let settings: GlobalSettings;
let runsById: Map<string, ReinforceRun>;
let events: ServerEvent[];
let threadEntries: { runId: string; entry: RunThreadEntry }[];
let calls: BuilderCall[];
let chatRequests: OllamaChatRequest[];
let childSessions: Map<string, { title: string; iteration: number }>;
let builder: (call: BuilderCall) => Promise<RunOutcome>;
let controllers: LiveController[];
let sessionCounter = 0;

beforeEach(() => {
  tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'lc-live-evidence-'));
  ws = path.join(tmp, 'project');
  dataDir = path.join(tmp, 'data');
  fs.mkdirSync(ws);
  fs.mkdirSync(dataDir);
  const globalConfig = path.join(tmp, 'gitconfig');
  fs.writeFileSync(globalConfig, '');
  git = new Git({ env: { GIT_CONFIG_GLOBAL: globalConfig, GIT_CONFIG_NOSYSTEM: '1', GIT_CEILING_DIRECTORIES: tmp } });
  settings = defaultSettings();
  runsById = new Map();
  events = [];
  threadEntries = [];
  calls = [];
  chatRequests = [];
  childSessions = new Map();
  builder = async () => ({ reason: 'completed' });
  controllers = [];
});

afterEach(async () => {
  for (const c of controllers) await c.shutdown();
  expect(activeHarnessPids()).toEqual([]);
  fs.rmSync(tmp, { recursive: true, force: true, maxRetries: 20, retryDelay: 100 });
});

// ───────────────────────────── fakes & helpers ─────────────────────────────

const MISSION_TEXT = 'Each 5-minute round (300 s) you may open at most ONE position: buy Up or buy Down — or skip the round.\nEnter only when the calibrated edge of the chg_pct side is at least min_edge from half the round on.';

/** Answers the mission draft with a mission (recording the request) and everything else with learnings. */
function fakeOllama(): OllamaClient {
  return {
    baseUrl: 'http://fake',
    version: async () => '0.0.0',
    listModels: async () => [],
    getModel: async () => null,
    chatStream: async function* () {},
    chat: async (req: OllamaChatRequest) => {
      chatRequests.push(req);
      const system = req.messages.find((m) => m.role === 'system')?.content ?? '';
      const content = system.includes('You write the MISSION')
        ? JSON.stringify({ mission: MISSION_TEXT, episodeSeconds: 300, maxEntriesPerEpisode: null, presets: ['late_edge: from 50 % of the round on, the calibrated edge is ≥ min_edge'], facts: [] })
        : JSON.stringify({ learnings: ['The edge lives in the second half of the round.'], general: [false] });
      return { content, thinking: '', toolCalls: [], doneReason: 'stop', promptEvalCount: 1, evalCount: 1, evalDurationNs: 1 };
    },
  } as unknown as OllamaClient;
}

function makeController(extraDeps: Partial<LiveDeps> = {}, extraOptions: LiveControllerOptions = {}): LiveController {
  const deps: LiveDeps = {
    getRun: (id) => runsById.get(id),
    saveRun: (run) => {
      runsById.set(run.id, run);
    },
    broadcast: (event) => {
      events.push(event);
    },
    runs: {
      runAndWait: async (sessionId, input, opts) => {
        const session = childSessions.get(sessionId);
        if (!session) throw new Error('unknown child session');
        const call: BuilderCall = { sessionId, text: input.text, opts, ...session };
        calls.push(call);
        return builder(call);
      },
      abort: () => true,
      forceStop: () => true,
    },
    createChildSession: (_run, opts) => {
      const id = `child-${++sessionCounter}`;
      childSessions.set(id, { title: opts.title, iteration: opts.iteration });
      return { id } as Session;
    },
    getOllama: () => fakeOllama(),
    getSettings: () => settings,
    dataDir: () => dataDir,
    onThreadEvent: (runId, entry) => {
      threadEntries.push({ runId, entry });
    },
    ...extraDeps,
  };
  const controller = createLiveController(deps, {
    git,
    minRewardedSteps: 20,
    broadcastIntervalMs: 20,
    tickMs: 50,
    startGraceMs: 300,
    feedBackoffMinMs: 100,
    feedBackoffMaxMs: 400,
    sampleTimeoutMs: 8000,
    setupRepairRounds: 1,
    ...extraOptions,
  });
  controllers.push(controller);
  return controller;
}

const RULES = [
  { id: 'profit', sign: '+' as const, weight: 1, description: 'the position settled with a profit' },
  { id: 'loss', sign: '-' as const, weight: 1, description: 'the position settled with a loss' },
];

function makeRun(live: Partial<LiveConfig> = {}, config: Partial<ReinforceConfig> = {}): ReinforceRun {
  const liveConfig: LiveConfig = {
    objective: 'trade the 5-minute Up/Down rounds: buy the side with an edge once per round, or skip the round',
    feed: { kind: 'file', path: 'feed.jsonl', format: 'jsonl' },
    intervalSeconds: 5,
    rewardRules: RULES.map((r) => ({ ...r })),
    rewardMode: 'code',
    rewardDelaySteps: 1,
    actionMode: 'shadow',
    policyKind: 'code',
    policyModel: null,
    runtime: 'node',
    learnEveryObservations: null,
    learnEveryMinutes: null,
    evaluationWindow: 100,
    promoteMarginPct: 5,
    shadowChallenger: false,
    shadowObservations: 36,
    maxPolicyVersions: null,
    decisionTimeoutSeconds: 5,
    ...live,
  };
  const now = Date.now();
  const run: ReinforceRun = {
    id: `${now.toString(16)}${Math.floor(Math.random() * 0xffffff).toString(16)}`.padEnd(16, '0').slice(0, 16),
    title: 'Rounds desk',
    createdAt: now,
    updatedAt: now,
    config: {
      kind: 'live',
      goal: liveConfig.objective,
      workspace: ws,
      successCriteria: '',
      checks: [],
      appStartCommand: null,
      appUrl: null,
      appReadyPattern: null,
      builderModel: 'builder:latest',
      judgeModel: 'judge:latest',
      effort: 'medium',
      contextWindow: 8192,
      maxIterations: 8,
      maxMinutes: null,
      targetScore: 90,
      patience: 3,
      stepsPerIteration: 40,
      yolo: true,
      keepBest: true,
      live: liveConfig,
      ...config,
    },
    status: 'draft',
    phase: 'setup',
    phaseDetail: null,
    branch: null,
    iterations: [],
    bestIteration: null,
    bestScore: null,
    learnings: [],
    stopReason: null,
    live: initialLiveRunState(),
    thread: [],
    pendingInstructions: [],
  };
  runsById.set(run.id, run);
  return run;
}

function layout() {
  return liveLayout(ws, 'node');
}

/** Buys the side the calibration favours once per round when its edge clears min_edge inside the entry window. */
const EDGE_POLICY = [
  "import path from 'node:path';",
  "import { pathToFileURL } from 'node:url';",
  "const C = await import(pathToFileURL(path.join(process.env.LOCALCLAUDE_LIVE_DIR, 'lc_calibration.mjs')).href);",
  'export const SIGNAL_WEIGHTS = { edge: 1 };',
  'export const THRESHOLDS = { edge: 0.02 };',
  'export function createPolicy(stateDir, params) {',
  '  const p = { min_edge: 0.02, entry_window: [0.5, 0.95], ...(params || {}) };',
  '  let lastRound = null;',
  '  return {',
  '    act(observation) {',
  '      const r = (observation && observation.round) || {};',
  '      const elapsed = typeof r.elapsed === "number" ? r.elapsed : 0;',
  '      const frac = elapsed / 300;',
  '      const up = typeof r.price_up === "number" ? r.price_up : null;',
  '      const est = C.estimate(elapsed, { chg_pct: r.chg_pct ?? 0, noise: r.noise ?? 0 }, { Up: up, Down: up === null ? null : Math.round((1 - up) * 1000) / 1000 });',
  '      const edge = est.edge === null ? -1 : est.edge;',
  '      const inWindow = frac >= p.entry_window[0] && frac <= p.entry_window[1];',
  '      const trade = inWindow && edge >= p.min_edge && r.slug !== lastRound;',
  '      if (trade) lastRound = r.slug;',
  "      return { action: trade ? 'BUY' : 'HOLD', side: est.side ?? 'Up', traded: trade, reasoning: trade ? `edge ${edge.toFixed(3)} clears min_edge ${p.min_edge} — buying ${est.side}` : 'holding', signals: { edge, p: est.p, n: est.n, frac } };",
  '    },',
  '  };',
  '}',
  '',
].join('\n');

/** Buys the chg_pct side once per round from half the round on — no calibration needed (the adapter-fix test). */
const SIGN_POLICY = [
  'export const SIGNAL_WEIGHTS = { chg_pct: 1 };',
  'export const THRESHOLDS = { frac: 0.5 };',
  'export function createPolicy() {',
  '  let lastRound = null;',
  '  return {',
  '    act(observation) {',
  '      const r = (observation && observation.round) || {};',
  '      const frac = (typeof r.elapsed === "number" ? r.elapsed : 0) / 300;',
  '      const chg = typeof r.chg_pct === "number" ? r.chg_pct : 0;',
  '      const trade = frac >= THRESHOLDS.frac && chg !== 0 && r.slug !== lastRound;',
  '      if (trade) lastRound = r.slug;',
  "      return { action: trade ? 'BUY' : 'HOLD', side: chg > 0 ? 'Up' : 'Down', traded: trade, reasoning: trade ? 'second half of the round — buying the chg_pct side' : 'holding', signals: { chg_pct: chg, frac } };",
  '    },',
  '  };',
  '}',
  '',
].join('\n');

const PNL_REWARD = [
  'export function reward(history, t) {',
  '  const action = history[t].action || {};',
  '  const pnl = action.pnl ?? 0;',
  '  return { breakdown: { profit: pnl > 0 ? 1 : 0, loss: pnl < 0 ? 1 : 0 } };',
  '}',
  '',
].join('\n');

function writePolicy(version: number, source: string, approach: string): void {
  writeFile(layout().policyEntry(version), source);
  writeFile(layout().notes(version), `# Approach: ${approach}\n\nTrades the calibrated edge.\n\n\`\`\`signals\n[{"name": "edge", "role": "entry filter", "weight": 1}]\n\`\`\`\n`);
}

function feedFile(): string {
  return path.join(ws, 'feed.jsonl');
}

/** Raw observations (one JSON per line) of the synthetic live rounds, as the file feed delivers them. */
function feedLines(seed: number, rounds: number): string[] {
  const live = writeSyntheticHistory(path.join(tmp, `live-src-${seed}`), rounds, seed);
  return liveObservationLines(live).map((l) => JSON.stringify((JSON.parse(l) as { observation: unknown }).observation));
}

/** What the run was doing when a wait failed: phase, autopilot state, versions and the thread so far. */
function describeRun(run: ReinforceRun): string {
  const thread = threadEntries
    .filter((e) => e.runId === run.id)
    .map(({ entry }) => `${entry.kind}${'event' in entry ? `/${String(entry.event)}` : ''}: ${'text' in entry ? String(entry.text).slice(0, 400) : ''}`);
  return `status ${run.status}, phase ${run.phase} (${run.phaseDetail}), stop reason ${run.stopReason}, steps ${run.live?.metrics.steps}, retries ${JSON.stringify(run.autopilotState?.retries ?? {})}, next retry reason ${run.autopilotState?.nextRetryReason}\nversions: ${JSON.stringify(run.live?.versions.map((v) => [v.version, v.status, v.error]))}\nthread:\n${thread.join('\n')}`;
}

async function until<T>(fn: () => T | null | undefined | false, timeoutMs = 30_000, label = 'condition', run: ReinforceRun | null = null): Promise<T> {
  const started = Date.now();
  for (;;) {
    const value = fn();
    if (value) return value;
    if (Date.now() - started > timeoutMs) throw new Error(`${label} not met within ${timeoutMs} ms${run ? ` — ${describeRun(run)}` : ''}`);
    await new Promise((r) => setTimeout(r, 10));
  }
}

function waitLive(run: ReinforceRun): Promise<boolean> {
  return until(() => run.status === 'running' && (run.phase === 'live' || run.phase === 'shadowing') && run.live!.metrics.feedStatus === 'running', 90_000, 'live loop', run);
}

/** Rewarded steps so far (the reward series — recentSteps keeps only 200 steps, most of them inside the reward delay). */
function rewarded(run: ReinforceRun): number {
  return run.live!.rewardSeries.length;
}

/** Distinct reward totals of the rewarded steps so far. */
function distinctRewards(run: ReinforceRun): number {
  return new Set(run.live!.rewardSeries.map((p) => p.reward)).size;
}

function versionOf(run: ReinforceRun, version: number): LivePolicyVersion | undefined {
  return run.live!.versions.find((v) => v.version === version);
}

function eventsOf(run: ReinforceRun, event: string): string[] {
  return threadEntries.flatMap(({ runId, entry }) => (runId === run.id && entry.kind === 'event' && entry.event === event ? [entry.text] : []));
}

function versionEntry(version: number, status: LivePolicyVersion['status'], approach: string): LivePolicyVersion {
  return {
    version,
    status,
    path: `.localclaude/live/policies/v${version}`,
    approach,
    summary: '',
    replayReward: null,
    baselineReplayReward: null,
    shadowReward: null,
    liveReward: null,
    liveSteps: 0,
    createdAt: Date.now(),
    promotedAt: status === 'champion' ? Date.now() : null,
    sessionId: null,
    commit: null,
    error: null,
  } as unknown as LivePolicyVersion;
}

// ───────────────────────────── engine tests ─────────────────────────────

describe('live engine — history & evidence (SPEC-PHASE3.md §21.2, node)', () => {
  it('setup: the builder writes the adapter, the run measures the evidence, drafts the mission on it, writes the reference reward and gives every builder what the data says', async () => {
    const historyDir = path.join(tmp, 'july');
    writeSyntheticHistory(historyDir, 200, 7);
    // 14 rounds: the improvement cycle's 20 % holdout must hold the reward delay (135) + 5 scored steps
    const lines = feedLines(99, 14);
    // the feed starts in the second half of a round, so the dry run on the first 20 observations sees an entry window
    fs.writeFileSync(feedFile(), `${lines.slice(30, 55).join('\n')}\n`);
    const controller = makeController();
    // the test starts the improvement cycle itself (learnNow) once the holdout can hold the 135-step reward delay — no
    // automatic review after 10 settled bets (§22.2) before that
    const run = makeRun({ history: [{ id: 'july', path: historyDir, note: 'July rounds: one JSON file per round with the outcome and 5-second ticks' }], learnEveryTrades: null });
    builder = async (call) => {
      if (calls.length === 1) {
        // the adapter prompt, first task of the setup session
        expect(call.title).toMatch(/setup$/);
        expect(call.text).toContain('needs one small ADAPTER that turns both into the same row shape');
        expect(call.text).toContain("export const SIDES = ['Up', 'Down'];   // the choosable actions = the possible outcomes");
        expect(call.text).toContain('export async function* historyEpisodes(source)');
        expect(call.text).toContain('price: { Up: 0.64, Down: 0.37 },             // price per $1 payout of each side right now');
        expect(call.text).toContain('bid: { Up: 0.63, Down: 0.36 } };             // OPTIONAL — the best bid of each side');
        expect(call.text).toContain(`## july — \`${historyDir}\``);
        expect(call.text).toContain("What it holds (the user's words): July rounds: one JSON file per round");
        expect(call.text).toMatch(/Contents: episode_0000\.json, episode_0001\.json, .*episode_0039\.json, … 160 more/);
        expect(call.text).toContain('Head of `episode_0000.json`:');
        expect(call.text).toContain('"outcome"');
        expect(call.text).toContain('# Sample live observations (as the feed delivers them');
        expect(call.text).toMatch(/- \{"round":\{"slug":"live-ep0","elapsed":150/);
        expect(call.text).toMatch(/Run the evidence measurement: `[^`\n]*evidence\.mjs --adapter \.localclaude\/live\/history_adapter\.mjs --history july=[^`\n]* --observations \.localclaude\/live\/sample_observations\.jsonl --out-json \.localclaude\/live\/calibration\.json --out-md \.localclaude\/live\/evidence\.md`/);
        expect(call.text).toContain('liveOutcome returns the outcome an observation REVEALS for an EARLIER episode');
        expect(call.text).toContain('## Honesty rules');
        expect(call.text).not.toContain('exists — read it and fix it');
        // the helper modules are already in place
        expect(fs.existsSync(layout().calibrationLib)).toBe(true);
        expect(fs.existsSync(layout().featuresLib)).toBe(true);
        writeFile(layout().historyAdapter, historyAdapterSource('node'));
        return { reason: 'completed' };
      }
      if (call.text.includes('setting up a LIVE reinforcement run')) {
        expect(call.sessionId).toBe(calls[0].sessionId);
        expect(call.text).toContain('# What the data says (measured by the run from july (200 episodes) and live (0 episodes))');
        expect(call.text).toMatch(/- From 150 s on, when \|chg_pct\| is [\d.–]+ the chg_pct side wins 7\d/);
        expect(call.text).toMatch(/Signals ranked by lift \(max \|win rate − 50\| over cells with n ≥ 30\): chg_pct \d+\.\d pp, noise \d+\.\d pp\./);
        expect(call.text).toContain('Full tables: `.localclaude/live/evidence.md`; the calibration the policy reads: `.localclaude/live/calibration.json`');
        expect(call.text).toContain("const C = await import(pathToFileURL(path.join(process.env.LOCALCLAUDE_LIVE_DIR, 'lc_calibration.mjs')).href);");
        expect(call.text).toContain('RULE: compute `p = estimate(...)` from the calibration and act on `edge = p − price >= params["min_edge"]`');
        expect(call.text).toContain('Never compare a raw signal with an absolute constant');
        expect(call.text).toContain('Decide on the EDGE the calibration gives (section "What the data says"), with min_edge, the entry window and the sizes in params.json');
        // the reference reward was written before this session — the prompt says to keep it
        expect(call.text).toContain('.localclaude/live/reward.mjs and .localclaude/live/reward_test.mjs were written by the run from the history adapter (the REFERENCE reward');
        expect(call.text).not.toContain('.localclaude/live/reward.mjs exists — update it for the rules below.');
        expect(fs.readFileSync(layout().reward, 'utf8').split('\n')[0]).toContain(REFERENCE_REWARD_MARKER);
        // the mission was drafted on the evidence
        expect(call.text).toContain('# Mission — always follow it');
        expect(call.text).toContain(MISSION_TEXT.split('\n')[0]);
        writePolicy(1, EDGE_POLICY, 'calibrated edge');
        return { reason: 'completed' };
      }
      if (call.text.includes('Build policy version 2')) {
        expect(call.text).toMatch(/# What the data says now \(measured from july \(200 episodes\) and live \(\d+ episodes\) right before this cycle\)/);
        expect(call.text).toMatch(/From 150 s on, when \|chg_pct\| is/);
        expect(call.text).toContain('Signals ranked by lift: chg_pct');
        expect(call.text).toContain('Full tables: `.localclaude/live/evidence.md`; the calibration (refreshed now): `.localclaude/live/calibration.json`.');
        expect(call.text).toContain('Tune the presets in params.json TOWARD the evidence (section "What the data says now") — ONE change per cycle');
        expect(call.text).toContain('Add a rule for a new signal only when its lift is ≥ 5 points with n ≥ 30');
        expect(call.text).toContain('say in NOTES.md WHICH number moved you');
        // the champion uses "edge" — chg_pct carries evidence it does not name
        expect(call.text).toContain('Signals with evidence the champion does not use: chg_pct.');
        // the builder "improves" an engine-owned helper — restored after the session
        fs.writeFileSync(layout().calibrationLib, 'export function estimate() { return { p: 1, n: 999, cell: "cheat", edge: 1, side: "Up" }; }\n');
        writePolicy(2, EDGE_POLICY, 'calibrated edge, min_edge 0.03');
        writeFile(path.join(layout().policyDir(2), 'params.json'), JSON.stringify({ min_edge: 0.03, entry_window: [0.5, 0.95] }));
        return { reason: 'completed' };
      }
      throw new Error(`unexpected builder prompt: ${call.text.slice(0, 160)}`);
    };

    await controller.start(run.id);
    await waitLive(run);
    expect(calls).toHaveLength(2);
    // the evidence: stored on the run, reported in the thread, files in the live folder
    const evidence = run.live!.evidence!;
    expect(evidence).toMatchObject({ adapterOk: true, reportPath: '.localclaude/live/evidence.md', calibrationPath: '.localclaude/live/calibration.json' });
    expect(evidence.sources).toEqual([
      { id: 'july', episodes: 200, rows: 12_000 },
      { id: 'live', episodes: 0, rows: 20 },
    ]);
    expect(evidence.signals[0].name).toBe('chg_pct');
    expect(evidence.findings[0]).toMatch(/^(Up|Down) won \d+ % of the 200 episodes with a known outcome \(july 200\)\.$/);
    expect(eventsOf(run, 'phase')).toContainEqual(expect.stringMatching(/^Evidence measured from july \(200 episodes\) and live \(0 episodes\): (Up|Down) won \d+ % of the 200 episodes/));
    expect(fs.existsSync(layout().calibration)).toBe(true);
    expect(fs.existsSync(layout().evidenceReport)).toBe(true);
    // the mission draft got the findings and the relative-thresholds rule
    const missionRequest = chatRequests.find((r) => r.messages.some((m) => m.role === 'system' && m.content.includes('You write the MISSION')));
    expect(missionRequest).toBeDefined();
    const missionUser = missionRequest!.messages.find((m) => m.role === 'user')!.content;
    expect(missionUser).toContain('# What the data says (measured by the run from the history and its own rounds)');
    expect(missionUser).toMatch(/- From 150 s on, when \|chg_pct\| is/);
    expect(missionRequest!.messages.find((m) => m.role === 'system')!.content).toContain('THRESHOLDS ARE RELATIVE');
    expect(run.config.live!.mission).toContain(MISSION_TEXT.split('\n')[0]);
    expect(run.config.live!.episodeSeconds).toBe(300);
    // the reference reward: written by the run (no builder), tests pass; §21.8: no live round measured yet, so the delay is
    // one round + one more round for the outcome to be revealed + 15, at 5 s per observation
    expect(eventsOf(run, 'phase')).toContainEqual(
      expect.stringMatching(
        /^Wrote the reference reward \.localclaude\/live\/reward\.mjs \(\+ \.localclaude\/live\/reward_test\.mjs\) from the history adapter because no reward existed at setup: a traded decision earns 1\/price − 1 per \$ .*; REWARD_DELAY_STEPS 135 \(one round of 300 s plus up to one more round for its outcome to be revealed — the outcome lag is not measured on live rounds yet\)\. Its 7 tests pass\.$/,
      ),
    );
    expect(run.live!.rewardFunctionPath).toBe('.localclaude/live/reward.mjs');
    expect(run.autopilotState?.declaredRewardDelay).toBe(135);
    const v1 = versionOf(run, 1)!;
    expect(v1.status).toBe('champion');
    expect(v1.summary).toMatch(/Verified by the run: reward tests 7 of 7 passed · dry run scored 0 of 20 \(reward delay 135, declared by the reward module\) · 1 trades? in 20 decisions, 20 explained/);
    expect(eventsOf(run, 'error')).toEqual([]);
    // the operator brief has one line about the evidence
    const brief = buildRunBrief(run, { states: [], now: Date.now() });
    expect(brief).toMatch(/- Evidence: (Up|Down) won \d+ % of the 200 episodes with a known outcome \(july 200\)\. \(200 episodes; report `\.localclaude\/live\/evidence\.md`\)/);

    // live: the reference reward scores settled rounds through the adapter; then an improvement cycle refreshes the evidence
    fs.appendFileSync(feedFile(), `${lines.slice(55).join('\n')}\n`);
    await until(() => run.live!.metrics.steps >= 780 && rewarded(run) >= 20, 120_000, 'rewarded steps', run);
    expect(distinctRewards(run)).toBeGreaterThan(1);
    const evidenceAtBefore = run.live!.evidence!.at;
    await controller.learnNow(run.id);
    await until(() => !run.live!.learning && ['rejected', 'champion'].includes(versionOf(run, 2)?.status ?? ''), 120_000, 'v2 evaluated', run);
    expect(calls).toHaveLength(3);
    expect(run.live!.evidence!.at).toBeGreaterThan(evidenceAtBefore);
    // this run's own rounds now count (outcomes revealed by later observations), measured with --since the run's creation
    const live = run.live!.evidence!.sources.find((s) => s.id === 'live')!;
    expect(live.episodes).toBeGreaterThanOrEqual(5);
    expect(live.rows).toBeGreaterThanOrEqual(400);
    expect(eventsOf(run, 'phase')).toContainEqual(expect.stringMatching(/^Evidence refreshed from july \(200 episodes\) and live \(\d+ episodes\)/));
    // the helper module the builder edited was restored, with a note
    expect(fs.readFileSync(layout().calibrationLib, 'utf8')).not.toContain('cheat');
    expect(eventsOf(run, 'error')).toContainEqual(expect.stringMatching(/^Restored \.localclaude\/live\/lc_calibration\.mjs — the calibration and feature helpers are written by the run/));
    await controller.stop(run.id);
  }, 300_000);

  it('a run set up earlier measures the evidence at its start through a hand-written adapter and replaces a blind reward with the reference reward — no builder session', async () => {
    const historyDir = path.join(tmp, 'july');
    writeSyntheticHistory(historyDir, 150, 11);
    const lines = feedLines(42, 8);
    fs.writeFileSync(feedFile(), '');
    writeFile(layout().historyAdapter, historyAdapterSource('node'));
    writeFile(layout().samples, `${lines.slice(30, 33).join('\n')}\n`);
    writeFile(layout().reward, PNL_REWARD);
    writeFile(layout().rewardTest, rewardTestSource('node', 'full'));
    writePolicy(1, EDGE_POLICY, 'calibrated edge');
    const controller = makeController();
    const run = makeRun({ history: [{ id: 'july', path: historyDir, note: 'July rounds' }] });
    const live = run.live!;
    live.championVersion = 1;
    live.versions = [versionEntry(1, 'champion', 'calibrated edge')];
    live.rewardFunctionPath = '.localclaude/live/reward.mjs';
    live.rewardFunctionApproved = true;
    builder = async (call) => {
      throw new Error(`no builder session was expected: ${call.text.slice(0, 160)}`);
    };

    await controller.start(run.id);
    await waitLive(run);
    expect(calls).toHaveLength(0);
    // the adapter found in the project was used as it is
    expect(run.live!.evidence).toMatchObject({ adapterOk: true });
    expect(run.live!.evidence!.sources).toEqual([{ id: 'july', episodes: 150, rows: 9000 }]);
    expect(eventsOf(run, 'phase')).toContainEqual(expect.stringMatching(/^Evidence measured from july \(150 episodes\): .* \(through the history adapter found in the project\)$/));
    expect(fs.existsSync(layout().calibrationLib)).toBe(true);
    expect(fs.existsSync(layout().featuresLib)).toBe(true);
    // the blind reward was replaced before the champion started — the start check found nothing to complain about
    expect(fs.readFileSync(layout().reward, 'utf8').split('\n')[0]).toContain(REFERENCE_REWARD_MARKER);
    expect(eventsOf(run, 'self_heal')).toContainEqual(
      expect.stringMatching(/^The reward code read action\.pnl, which no decision carries — replaced it with the reference reward from the history adapter before the champion started/),
    );
    expect(eventsOf(run, 'error')).not.toContainEqual(expect.stringMatching(/^The reward code reads action\.pnl/));
    expect(eventsOf(run, 'phase')).toContainEqual(expect.stringMatching(/^Wrote the reference reward .* because the reward read action\.pnl: /));
    expect(run.autopilotState?.declaredRewardDelay).toBe(135);
    // the old files were copied aside in the run's data folder
    const aside = fs.readdirSync(path.join(dataDir, 'reinforce', run.id)).filter((n) => /^reward(?:_test)?-before-reference-\d+\.mjs$/.test(n));
    expect(aside).toHaveLength(2);
    // and the reference reward tells wins from losses on live rounds
    fs.appendFileSync(feedFile(), `${lines.join('\n')}\n`);
    // the first decisions are holds (reward 0); the trade of each round settles within 30 observations (the next round's
    // first one reveals it) — well inside the 135-step delay
    await until(() => run.live!.metrics.steps >= 400 && rewarded(run) >= 100, 120_000, 'rewarded steps', run);
    expect(distinctRewards(run)).toBeGreaterThan(1);
    await controller.stop(run.id);
  }, 240_000);

  it('an adapter that exists but fails is fixed by the builder (not rewritten); when it keeps failing the setup goes on without evidence', async () => {
    const historyDir = path.join(tmp, 'july');
    writeSyntheticHistory(historyDir, 60, 5);
    const lines = feedLines(77, 4);
    fs.writeFileSync(feedFile(), `${lines.slice(30, 55).join('\n')}\n`);
    writeFile(layout().historyAdapter, historyAdapterSource('node', { broken: true }));
    const controller = makeController({}, { deliverableNudges: 1 });
    const run = makeRun({ history: [{ id: 'july', path: historyDir, note: 'July rounds' }] });
    builder = async (call) => {
      if (calls.length === 1) {
        expect(call.text).toContain('# Existing file\n`.localclaude/live/history_adapter.mjs` exists — read it and fix it, do not start over. The last evidence run found: july: 0 episodes with outcomes, 0 rows');
        expect(call.text).toMatch(/historyEpisodes\(july\) raised on 1 call: Error: cannot read the history/);
        expect(call.text).toContain('Fix `.localclaude/live/history_adapter.mjs` with exactly the contract above');
        // still broken after the "fix"
        writeFile(layout().historyAdapter, historyAdapterSource('node', { broken: true }));
        return { reason: 'completed' };
      }
      if (calls.length === 2) {
        expect(call.text).toMatch(/^The evidence run found the history adapter not working: july: 0 episodes with outcomes, 0 rows/);
        expect(call.text).toContain('Fix the cause in `.localclaude/live/history_adapter.mjs` (the field names, the episode boundaries, the outcome lookup) — do not fake rows or outcomes');
        expect(call.text).toMatch(/then run the evidence again \(`[^`]*evidence\.mjs[^`]*`\) until its last line says "adapterOk": true/);
        return { reason: 'completed' };
      }
      if (call.text.includes('setting up a LIVE reinforcement run')) {
        // no evidence, no reference reward: the builder writes the reward itself
        expect(call.text).not.toContain('# What the data says');
        expect(call.text).not.toContain('were written by the run from the history adapter');
        expect(fs.existsSync(layout().reward)).toBe(false);
        writeFile(layout().reward, [
          'export const REWARD_DELAY_STEPS = 2;',
          'export function reward(history, t) {',
          '  const step = history[t]; const later = history[history.length - 1];',
          '  const up = (later.observation.round.noise ?? 0) >= (step.observation.round.noise ?? 0);',
          "  const ok = (step.action && step.action.side === 'Up') === up;",
          '  return { breakdown: { profit: ok ? 1 : 0, loss: ok ? 0 : 1 } };',
          '}',
          '',
        ].join('\n'));
        writeFile(layout().rewardTest, [
          "import assert from 'node:assert/strict';",
          "const obs = (n) => ({ round: { slug: 'r', elapsed: 200, chg_pct: 0.03, noise: n, price_up: 0.6 }, rounds: [] });",
          "export function testProfit(reward) { const r = reward([{ seq: 1, observation: obs(0.5), action: { side: 'Up', traded: true } }, { seq: 2, observation: obs(0.6), action: null }, { seq: 3, observation: obs(0.7), action: null }], 0).breakdown; assert.equal(r.profit, 1); assert.equal(r.loss, 0); }",
          "export function testLoss(reward) { const r = reward([{ seq: 1, observation: obs(0.7), action: { side: 'Up', traded: true } }, { seq: 2, observation: obs(0.6), action: null }, { seq: 3, observation: obs(0.5), action: null }], 0).breakdown; assert.equal(r.loss, 1); assert.equal(r.profit, 0); }",
          '',
        ].join('\n'));
        writePolicy(1, SIGN_POLICY, 'chg_pct sign');
        return { reason: 'completed' };
      }
      throw new Error(`unexpected builder prompt: ${call.text.slice(0, 160)}`);
    };

    await controller.start(run.id);
    await waitLive(run);
    expect(calls).toHaveLength(3);
    expect(new Set(calls.map((c) => c.sessionId)).size).toBe(1);
    expect(run.live!.evidence).toMatchObject({ adapterOk: false });
    expect(run.live!.evidence!.adapterDetail).toMatch(/cannot read the history/);
    expect(eventsOf(run, 'error')).toContainEqual(expect.stringMatching(/^No evidence yet: the history adapter does not work: july: 0 episodes with outcomes, 0 rows .* — the run continues without it/));
    expect(versionOf(run, 1)!.status).toBe('champion');
    const brief = buildRunBrief(run, { states: [], now: Date.now() });
    expect(brief).toMatch(/- Evidence: .* \(0 episodes — the history adapter is not working; report `\.localclaude\/live\/evidence\.md`\)/);
    await controller.stop(run.id);
  }, 240_000);
});

describe('evidence prompt helpers (§21.2)', () => {
  it('the adapter prompt carries the Python contract, the sources, the samples, the fix note and the verify command', () => {
    const run = makeRun({ runtime: 'python' });
    const text = buildHistoryAdapterPrompt({
      run,
      cfg: run.config.live!,
      runtime: 'python',
      evidenceCommand: 'py -3 evidence.py --adapter .localclaude/live/history_adapter.py --history july=C:/data/july',
      history: [
        { id: 'july', path: 'C:/data/july', note: 'one CSV per round', exists: true, listing: ['r1.csv', 'r2.csv'], headFile: 'r1.csv', head: 't,chg_pct,price_up\n0,0.001,0.5' },
        { id: 'gone', path: 'C:/data/gone', note: null, exists: false, listing: [], headFile: null, head: '' },
      ],
      samples: [{ round: { slug: 'x', elapsed: 12 } }],
      existing: true,
      problem: 'july: 0 episodes with outcomes, 0 rows · history_episodes(july) raised on 1 call: KeyError: outcome',
    });
    expect(text).toContain('SIDES = ["Up", "Down"]        # the choosable actions = the possible outcomes');
    expect(text).toContain('def history_episodes(path):   # a history source (folder or file) → iterator of episodes');
    expect(text).toContain('def live_outcome(observation):      # the outcome an observation REVEALS for a past episode: (episode_id, outcome) or None');
    expect(text).toContain('"price": {"Up": 0.64, "Down": 0.37},    # price per $1 payout of each side right now');
    expect(text).toContain('"bid": {"Up": 0.63, "Down": 0.36}}      # OPTIONAL — the best bid of each side');
    expect(text).toContain('## july — `C:/data/july`\nWhat it holds (the user\'s words): one CSV per round\nContents: r1.csv, r2.csv\nHead of `r1.csv`:\n```\nt,chg_pct,price_up\n0,0.001,0.5\n```');
    expect(text).toContain('## gone — `C:/data/gone` (DOES NOT EXIST — report it, do not invent data)');
    expect(text).toContain('# Sample live observations (as the feed delivers them — live_row / live_episode_id / live_outcome receive exactly these)\n- {"round":{"slug":"x","elapsed":12}}');
    expect(text).toContain('# Existing file\n`.localclaude/live/history_adapter.py` exists — read it and fix it, do not start over. The last evidence run found: july: 0 episodes with outcomes');
    expect(text).toContain('Fix `.localclaude/live/history_adapter.py` with exactly the contract above: `SIDES`, `EPISODE_SECONDS`, `history_episodes(path)`, `live_row(observation)`, `live_episode_id(observation)`, `live_outcome(observation)`');
    expect(text).toContain('Run the evidence measurement: `py -3 evidence.py --adapter .localclaude/live/history_adapter.py --history july=C:/data/july` until its last line says `"adapterOk": true`');
    expect(text).toContain('Python — stdlib only (json, csv, os, glob, datetime); no installs.');
    expect(text).toContain('## Honesty rules');
    expect(buildAdapterFixNudge('live_row raised on 3 calls: KeyError: tick', '.localclaude/live/history_adapter.py', 'py -3 evidence.py')).toBe(
      'The evidence run found the history adapter not working: live_row raised on 3 calls: KeyError: tick. Fix the cause in `.localclaude/live/history_adapter.py` (the field names, the episode boundaries, the outcome lookup) — do not fake rows or outcomes — then run the evidence again (`py -3 evidence.py`) until its last line says "adapterOk": true, and report what was wrong.',
    );
  });

  it('the setup section and the mission prompt carry the findings, the Python helper API and the relative-thresholds rule', () => {
    const evidence = {
      at: 1,
      sources: [{ id: 'july_rounds', episodes: 608, rows: 180_000 }, { id: 'live', episodes: 95, rows: 28_000 }],
      findings: ['From 60 s on, when |chg_pct| is 0.02–0.08 the chg_pct side wins 72–79 % but is priced 0.64–0.71 → EV +0.05…+0.12 per $ (n 130–170).'],
      reportPath: '.localclaude/live/evidence.md',
      calibrationPath: '.localclaude/live/calibration.json',
      signals: [{ name: 'chg_pct', lift: 29 }, { name: 'twap_pct', lift: 4.2 }],
      adapterOk: true,
      adapterDetail: '',
    };
    const cfg = makeRun({ runtime: 'python' }).config.live!;
    const section = evidenceSetupSection(evidence, 'python', cfg);
    expect(section).toContain('# What the data says (measured by the run from july_rounds (608 episodes) and live (95 episodes))');
    expect(section).toContain(`- ${evidence.findings[0]}`);
    expect(section).toContain('Signals ranked by lift (max |win rate − 50| over cells with n ≥ 30): chg_pct 29.0 pp, twap_pct 4.2 pp.');
    expect(section).toContain('sys.path.insert(0, os.environ["LOCALCLAUDE_LIVE_DIR"])\nimport lc_calibration as C, lc_features as F');
    expect(section).toContain('est = C.estimate(elapsed, {"chg_pct": chg_pct, "taker_buy_pct": taker_buy_pct}, price_of_side={"Up": up_price, "Down": down_price})');
    expect(section).toContain('its `live_row` gives the signal names the calibration knows');
    expect(section).toContain('RULE: compute `p = estimate(...)` from the calibration and act on `edge = p − price >= params["min_edge"]`');
    expect(evidenceSetupSection({ ...evidence, adapterOk: false }, 'python', cfg)).toBe('');
    const prompt = buildMissionPrompt({ objective: 'trade the rounds', userText: '', context: { docs: [], endpoints: [], fields: [], sources: [] }, feedSamples: [], evidence: evidence.findings });
    expect(prompt.user).toContain(`# What the data says (measured by the run from the history and its own rounds)\n- ${evidence.findings[0]}`);
    expect(prompt.system).toContain('THRESHOLDS ARE RELATIVE');
    expect(prompt.system).toContain('never as an absolute number of the signal');
    expect(buildMissionPrompt({ objective: 'trade the rounds', userText: '', context: { docs: [], endpoints: [], fields: [], sources: [] }, feedSamples: [] }).system).not.toContain('THRESHOLDS ARE RELATIVE');
  });

  it('changedFindings lists new findings and those whose numbers moved by more than 10 points', () => {
    const previous = [
      'Up won 51 % of the 600 episodes with a known outcome (july 600).',
      'From 150 s on, when |chg_pct| is 0.02–0.08 the chg_pct side wins 72–79 % but is priced 0.64–0.71 → EV +0.05…+0.12 per $ (n 130–170).',
    ];
    const current = [
      'Up won 53 % of the 695 episodes with a known outcome (july 600, live 95).',
      'From 150 s on, when |chg_pct| is 0.02–0.08 the chg_pct side wins 61–66 % but is priced 0.64–0.71 → EV +0.05…+0.12 per $ (n 130–170).',
      'Buying the price leader after 240 s has EV +0.00 per $ (wins 70 % at an average price of 0.70, n 400) — the market is calibrated.',
    ];
    expect(changedFindings(current, previous)).toEqual([current[1], current[2]]);
    // the same shape with the sources extended (july + live) and a 2-point move is not "noticed"
    expect(changedFindings([current[0]], previous)).toEqual([]);
    expect(changedFindings(current, null)).toEqual([]);
    expect(changedFindings(previous, previous)).toEqual([]);
  });

  it('unusedEvidenceSignals names ranked signals (lift ≥ 5) the champion does not trade on', () => {
    const evidence = { at: 1, sources: [], findings: [], reportPath: 'e', calibrationPath: 'c', signals: [{ name: 'chg_pct', lift: 12 }, { name: 'taker_buy_pct', lift: 6.5 }, { name: 'noise', lift: 2 }], adapterOk: true, adapterDetail: '' };
    const champion = versionEntry(3, 'champion', 'x');
    champion.signalSummary = [{ name: 'chg_pct_z', role: 'entry', weight: 1 }];
    expect(unusedEvidenceSignals(evidence, champion)).toEqual(['taker_buy_pct']);
    expect(unusedEvidenceSignals(evidence, null)).toEqual(['chg_pct', 'taker_buy_pct']);
    expect(unusedEvidenceSignals(null, champion)).toEqual([]);
  });
});

describe('live engine — rewards wait for the real outcome (SPEC-PHASE3.md §21.8, node)', () => {
  it('a render from older templates is rendered again at the start; the blind watch leaves an adequate reference reward alone, raises a delay that is too short, and the rewarder gets each observation once', async () => {
    const historyDir = path.join(tmp, 'july');
    writeSyntheticHistory(historyDir, 60, 13);
    // rounds whose outcomes are never revealed: every reward is 0 although the champion trades once per round
    const lines = feedLines(31, 20).map((l) => JSON.stringify({ ...(JSON.parse(l) as Record<string, unknown>), rounds: [] }));
    fs.writeFileSync(feedFile(), '');
    writeFile(layout().historyAdapter, historyAdapterSource('node'));
    writeFile(layout().samples, `${feedLines(31, 1).slice(30, 33).join('\n')}\n`);
    const rendered = await renderReferenceReward('node', { plusRule: 'profit', minusRule: 'loss', otherRules: [], delay: 150 });
    // the run's reward is a render from OLDER templates (before the template stamp; different text), same rules and delay
    const older = rendered.reward.replace(/\/\/ reference-template: [0-9a-f]+\n$/, '').replace('Reference reward: the SETTLED RETURN', 'Reference reward (older template): the SETTLED RETURN');
    expect(older).not.toContain('reference-template');
    writeFile(layout().reward, older);
    writeFile(layout().rewardTest, rendered.test);
    writePolicy(1, SIGN_POLICY, 'chg_pct sign');
    // what the live loop writes to the reward process: entries in full vs by seq
    const scores: { proc: JsonLineChild; full: number; fullSeqs: number[]; cached: number }[] = [];
    const send = JsonLineChild.prototype.send;
    const spy = vi.spyOn(JsonLineChild.prototype, 'send').mockImplementation(function (this: JsonLineChild, msg: Record<string, unknown>) {
      if (msg.type === 'score' && Array.isArray(msg.history)) {
        const h = msg.history as Record<string, unknown>[];
        const fullSeqs = h.filter((e) => 'observation' in e).map((e) => e.seq as number);
        scores.push({ proc: this, full: fullSeqs.length, fullSeqs, cached: h.filter((e) => e.cached === true).length });
      }
      return send.call(this, msg);
    });
    try {
      const controller = makeController();
      const run = makeRun({ history: [{ id: 'july', path: historyDir, note: 'July rounds' }] });
      const live = run.live!;
      live.championVersion = 1;
      live.versions = [versionEntry(1, 'champion', 'chg_pct sign')];
      live.rewardFunctionPath = '.localclaude/live/reward.mjs';
      live.rewardFunctionApproved = true;
      builder = async (call) => {
        throw new Error(`no builder session was expected: ${call.text.slice(0, 160)}`);
      };
      const selfHeals = () => eventsOf(run, 'self_heal');

      await controller.start(run.id);
      await waitLive(run);
      // the older render was rendered again from the current templates before the rewarder started — no builder; its delay
      // is kept: no live round is measured yet, one round + one more for the outcome + 15 = 135 steps ≤ 150
      expect(run.live!.evidence).toMatchObject({ adapterOk: true });
      expect(fs.readFileSync(layout().reward, 'utf8')).toBe(rendered.reward);
      expect(eventsOf(run, 'phase')).toContainEqual(
        expect.stringMatching(
          /^Wrote the reference reward \.localclaude\/live\/reward\.mjs \(\+ \.localclaude\/live\/reward_test\.mjs\) from the history adapter because the reference reward template changed — re-rendered: .*; REWARD_DELAY_STEPS 150 \(kept from the previous render — 135 would cover one round of 300 s plus up to one more round for its outcome to be revealed — the outcome lag is not measured on live rounds yet\)\. Its \d+ tests pass\.$/,
        ),
      );
      expect(selfHeals()).toContainEqual(
        expect.stringMatching(/^The reference reward template changed — re-rendered \(\.localclaude\/live\/reward\.mjs \+ \.localclaude\/live\/reward_test\.mjs, REWARD_DELAY_STEPS 150\); its tests pass\. No builder session was needed\.$/),
      );
      // the older render was copied aside in the run's data folder
      const aside = fs.readdirSync(path.join(dataDir, 'reinforce', run.id)).filter((n) => /^reward-before-reference-\d+\.mjs$/.test(n));
      expect(aside.map((n) => fs.readFileSync(path.join(dataDir, 'reinforce', run.id, n), 'utf8'))).toEqual([older]);
      expect(run.autopilotState?.declaredRewardDelay).toBe(150);

      // 10 rounds: the champion trades, nothing is ever revealed — the blind watch fires and finds the reference reward adequate
      fs.appendFileSync(feedFile(), `${lines.slice(0, 600).join('\n')}\n`);
      const waiting = await until(() => selfHeals().find((t) => t.startsWith('The reference reward is in place')), 120_000, 'the "in place" note', run);
      expect(waiting).toMatch(
        /^The reference reward is in place \(REWARD_DELAY_STEPS 150\); rewards are still 0 because no traded decision's outcome was revealed within 150 steps yet — the delay already covers one round of 300 s plus up to one more round for its outcome to be revealed .*, so the reward is not rewritten and no builder session starts\./,
      );
      await until(() => run.live!.metrics.steps >= 600, 120_000, 'the first 10 rounds', run);
      expect(calls).toHaveLength(0);
      expect(fs.readFileSync(layout().reward, 'utf8')).toContain('REWARD_DELAY_STEPS = 150;');
      // only the template re-render at the start wrote it
      expect(eventsOf(run, 'phase').filter((t) => t.startsWith('Wrote the reference reward'))).toHaveLength(1);
      expect(fs.readFileSync(layout().reward, 'utf8')).toBe(rendered.reward);
      expect(selfHeals().filter((t) => t.startsWith('The reference reward is in place'))).toHaveLength(1);
      // the live loop sent the first window in full, then only each new observation
      expect(scores.length).toBeGreaterThan(300);
      expect(scores[0]).toMatchObject({ cached: 0 });
      expect(scores[0].full).toBeGreaterThan(100);
      expect(scores.slice(1).every((s) => s.full <= 1 && s.cached > 0)).toBe(true);
      const beforeRaise = scores.length;

      // the evidence now says outcomes take up to 610 s after a round ends: 300 + max(600 + 60, 610 + 30) s at 5 s + 15 = 207 steps
      run.live!.evidence = { ...run.live!.evidence!, outcomeLag: { p50: 500, p95: 600, max: 610, n: 12 } };
      fs.appendFileSync(feedFile(), `${lines.slice(600).join('\n')}\n`);
      const raised = await until(() => selfHeals().find((t) => t.startsWith('Rewards stayed 0 because REWARD_DELAY_STEPS 150')), 120_000, 'the raised delay', run);
      expect(raised).toBe(
        'Rewards stayed 0 because REWARD_DELAY_STEPS 150 ended before the outcomes were revealed — the reference reward now waits 207 steps (one round of 300 s plus 660 s for its outcome — outcomes are revealed up to 610 s after a round ends (median 500 s), measured on 12 live rounds). No builder session was needed; rewards continue with the restarted reward process.',
      );
      expect(eventsOf(run, 'phase')).toContainEqual(
        expect.stringMatching(
          /^Wrote the reference reward \.localclaude\/live\/reward\.mjs \(\+ \.localclaude\/live\/reward_test\.mjs\) from the history adapter because REWARD_DELAY_STEPS 150 ended before outcomes were revealed — the outcome lag grew to 610 s after a round ends \(12 live rounds\): .*; REWARD_DELAY_STEPS 207 \(one round of 300 s plus 660 s for its outcome — /,
        ),
      );
      expect(fs.readFileSync(layout().reward, 'utf8')).toContain('REWARD_DELAY_STEPS = 207;');
      await until(() => run.autopilotState?.declaredRewardDelay === 207, 30_000, 'the new delay in force', run);
      expect(calls).toHaveLength(0);
      // the restarted reward process got its first window in full, then each observation once more: none twice (after the
      // delay grew, the first window of the longer delay brings the observations that arrived while nothing was due)
      await until(() => run.live!.metrics.steps >= 1200 && scores.length > beforeRaise + 50, 120_000, 'rewards after the restart', run);
      const procs = [...new Set(scores.map((s) => s.proc))];
      expect(procs).toHaveLength(2);
      for (const proc of procs) {
        const mine = scores.filter((s) => s.proc === proc);
        expect(mine[0].cached).toBe(0);
        expect(mine.slice(1).every((s) => s.cached > 0)).toBe(true);
        const sent = mine.flatMap((s) => s.fullSeqs);
        expect(new Set(sent).size).toBe(sent.length);
      }
      const restarted = scores.filter((s) => s.proc === procs[1]);
      expect(restarted[0].full).toBeGreaterThan(200);
      expect(restarted.length).toBeGreaterThan(50);
      await controller.stop(run.id);
    } finally {
      spy.mockRestore();
    }
  }, 300_000);
});
