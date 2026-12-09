import fs from 'node:fs';
import http from 'node:http';
import type { AddressInfo } from 'node:net';
import os from 'node:os';
import path from 'node:path';
import { afterEach, beforeEach, describe, expect, it } from 'vitest';
import type { GlobalSettings, PermissionMode, ServerEvent, Session } from '../../src/shared/protocol';
import type { EnvironmentProcessSpec, LiveConfig, LivePolicyStatus, LivePolicyVersion, ReinforceConfig, ReinforceRun } from '../../src/shared/reinforce';
import type { RunThreadEntry } from '../../src/shared/reinforceThread';
import type { RunOutcome } from '../../src/server/agent/types';
import type { OllamaChatRequest, OllamaClient } from '../../src/server/ollama/types';
import { defaultSettings } from '../../src/server/config';
import { Git } from '../../src/server/reinforce/git';
import { createLiveController, initialLiveRunState, type LiveController, type LiveControllerOptions, type LiveDeps } from '../../src/server/reinforce/live';
import { firstParagraph } from '../../src/server/reinforce/live/engine';
import { activeHarnessPids, runEnvSmoke } from '../../src/server/reinforce/live/harness';
import { liveLayout, resolveInterpreter, type LiveRuntime } from '../../src/server/reinforce/live/paths';
import { mapNumericLeaves, parseThresholds, probeSampleVariants, readSampleRows } from '../../src/server/reinforce/live/probe';
import { buildRunBrief } from '../../src/server/reinforce/operator';
import { delayedRewardSource } from './live-explained-fixtures';
import {
  FakeEnvironment,
  TOY_RULES,
  envClientSource,
  envSmokeSource,
  policySource,
  rewardFileName,
  rewardSource,
  rewardTestSource,
  sineObservations,
  writeEnvironmentInterfaceFiles,
  writeFile,
} from './live-fixtures';

/**
 * SPEC-PHASE3.md §15 with the real Node harness: setup stage 0 builds the environment interface against a real local
 * HTTP server (smoke: reads OK → missing field fails → nudge → fixed), later prompts carry ENVIRONMENT.md + the
 * client's signatures instead of the docs, engine-owned samples are restored after a builder edit, a changed client
 * re-runs the smoke, the dry run uses the delay the reward module declared, the trade probe decides the "never
 * trades" warning, and the measured figures go under the builder's report. The builder agent is faked.
 */

const pythonAvailable = await resolveInterpreter('python', os.tmpdir()).then(
  () => true,
  () => false,
);

interface BuilderCall {
  sessionId: string;
  text: string;
  opts: { maxAgentTurns?: number; permissionMode?: PermissionMode } | undefined;
  title: string;
  iteration: number;
}

interface Desk {
  origin: string;
  buys: Record<string, unknown>[];
  requests: string[];
  close(): Promise<void>;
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
let childSessions: Map<string, { title: string; iteration: number }>;
let builder: (call: BuilderCall) => Promise<RunOutcome>;
let controllers: LiveController[];
let desks: Desk[];
let nextT: number;
let sessionCounter = 0;

beforeEach(() => {
  tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'lc-live-iface-'));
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
  childSessions = new Map();
  builder = async () => ({ reason: 'completed' });
  controllers = [];
  desks = [];
  nextT = 0;
});

afterEach(async () => {
  for (const c of controllers) await c.shutdown();
  for (const d of desks) await d.close();
  expect(activeHarnessPids()).toEqual([]);
  fs.rmSync(tmp, { recursive: true, force: true, maxRetries: 20, retryDelay: 100 });
});

// ───────────────────────────── fakes & helpers ─────────────────────────────

/** A toy paper desk: GET /api/state → { tick: { t, value }, account }, GET /api/positions, GET /api/trades, POST /api/buy. */
async function startDesk(): Promise<Desk> {
  let t = 0;
  const buys: Record<string, unknown>[] = [];
  const requests: string[] = [];
  const server = http.createServer((req, res) => {
    const url = req.url ?? '/';
    requests.push(`${req.method} ${url}`);
    const json = (code: number, body: unknown) => {
      res.writeHead(code, { 'content-type': 'application/json' });
      res.end(JSON.stringify(body));
    };
    if (req.method === 'GET' && url === '/api') return json(200, { help: 'GET /api/state · GET /api/positions · GET /api/trades · POST /api/buy {side, amount, source}' });
    if (req.method === 'GET' && url === '/api/state') return json(200, { tick: sineObservations(1, 7, t++)[0], account: { cash: 1000 } });
    if (req.method === 'GET' && url === '/api/positions') return json(200, []);
    if (req.method === 'GET' && url === '/api/trades') return json(200, []);
    if (req.method === 'POST' && url === '/api/buy') {
      let body = '';
      req.on('data', (c: Buffer) => {
        body += c.toString();
      });
      req.on('end', () => {
        const b = JSON.parse(body || '{}') as Record<string, unknown>;
        buys.push(b);
        if (!(typeof b.amount === 'number' && b.amount > 0)) return json(400, { ok: false, error: 'amount must be > 0' });
        return json(200, { ok: true, order: b });
      });
      return;
    }
    return json(404, { error: 'not found' });
  });
  await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
  const { port } = server.address() as AddressInfo;
  const desk: Desk = {
    origin: `http://127.0.0.1:${port}`,
    buys,
    requests,
    close: () =>
      new Promise<void>((resolve) => {
        server.closeAllConnections?.();
        server.close(() => resolve());
      }),
  };
  desks.push(desk);
  return desk;
}

function fakeOllama(): OllamaClient {
  return {
    baseUrl: 'http://fake',
    version: async () => '0.0.0',
    listModels: async () => [],
    getModel: async () => null,
    chatStream: async function* () {},
    chat: async (_req: OllamaChatRequest) => ({
      content: JSON.stringify({ learnings: ['Momentum works on a smooth wave.'], general: [false] }),
      thinking: '',
      toolCalls: [],
      doneReason: 'stop',
      promptEvalCount: 1,
      evalCount: 1,
      evalDurationNs: 1,
    }),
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

function makeRun(live: Partial<LiveConfig> = {}, config: Partial<ReinforceConfig> = {}): ReinforceRun {
  const liveConfig: LiveConfig = {
    objective: 'predict whether the sine wave goes up or down next',
    feed: { kind: 'file', path: 'feed.jsonl', format: 'jsonl' },
    intervalSeconds: 0.2,
    rewardRules: TOY_RULES.map((r) => ({ ...r })),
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
    title: 'Toy desk',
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

function deskSpec(origin: string): EnvironmentProcessSpec {
  return {
    id: 'desk',
    name: 'Desk',
    command: 'npm start',
    cwd: null,
    readyUrl: `${origin}/api`,
    readyPattern: null,
    readyTimeoutSeconds: 60,
    restartOnExit: true,
    keepRunningWhenPaused: true,
  };
}

function layout() {
  return liveLayout(ws, 'node');
}

function writeRewardFiles(reward = rewardSource('node')): void {
  writeFile(layout().reward, reward);
  writeFile(layout().rewardTest, rewardTestSource('node', 'full'));
}

function writePolicy(version: number, source: string, approach: string): void {
  writeFile(layout().policyEntry(version), source);
  writeFile(layout().notes(version), `# Approach: ${approach}\n\nA ${approach} policy for the sine wave.\n`);
}

/** Echoes LOCALCLAUDE_ENV_URL in its action, so the test sees what the runner was started with. */
const ECHO_ENV_POLICY = [
  'export function createPolicy() {',
  '  return {',
  '    act() {',
  "      return { direction: 'up', envUrl: process.env.LOCALCLAUDE_ENV_URL ?? null, reasoning: 'always up', signals: { x: 1 }, traded: false };",
  '    },',
  '  };',
  '}',
  '',
].join('\n');

/** Trades when `observation[field]` clears THRESHOLDS[field] — with a field the feed does not deliver it never trades. */
function thresholdPolicy(field: string): string {
  return [
    `export const THRESHOLDS = { ${field}: 5 };`,
    'export function createPolicy() {',
    '  return {',
    '    act(observation) {',
    `      const v = observation.${field};`,
    `      const trade = typeof v === 'number' && v > THRESHOLDS.${field};`,
    `      return { direction: 'up', reasoning: trade ? '${field} clears the threshold — buying' : '${field} below the threshold — holding', signals: { ${field}: typeof v === 'number' ? v : 0, threshold: THRESHOLDS.${field} }, traded: trade };`,
    '    },',
    '  };',
    '}',
    '',
  ].join('\n');
}

function feedFile(): string {
  return path.join(ws, 'feed.jsonl');
}

function appendObservations(count: number): void {
  const rows = sineObservations(count, 11 + nextT, nextT).map((o) => JSON.stringify(o));
  nextT += count;
  fs.appendFileSync(feedFile(), `${rows.join('\n')}\n`);
}

async function until<T>(fn: () => T | null | undefined | false, timeoutMs = 30_000, label = 'condition'): Promise<T> {
  const started = Date.now();
  for (;;) {
    const value = fn();
    if (value) return value;
    if (Date.now() - started > timeoutMs) throw new Error(`${label} not met within ${timeoutMs} ms`);
    await new Promise((r) => setTimeout(r, 10));
  }
}

function waitLive(run: ReinforceRun): Promise<boolean> {
  return until(() => run.status === 'running' && (run.phase === 'live' || run.phase === 'shadowing') && run.live!.metrics.feedStatus === 'running', 60_000, 'live loop');
}

function rewarded(run: ReinforceRun): number {
  return run.live!.recentSteps.filter((s) => s.reward !== null).length;
}

function versionOf(run: ReinforceRun, version: number): LivePolicyVersion | undefined {
  return run.live!.versions.find((v) => v.version === version);
}

function eventsOf(run: ReinforceRun, event: string): string[] {
  return threadEntries.flatMap(({ runId, entry }) => (runId === run.id && entry.kind === 'event' && entry.event === event ? [entry.text] : []));
}

function policyEntries(run: ReinforceRun): { version: number; status: LivePolicyStatus; text: string }[] {
  return threadEntries.flatMap(({ runId, entry }) => (runId === run.id && entry.kind === 'policy' ? [{ version: entry.version, status: entry.status, text: entry.text }] : []));
}

const DOCS_SENTENCE = 'THE-FULL-DOCS-SENTENCE-ZZZ: every order walks the book like a FAK market order.';

// ───────────────────────────── engine tests ─────────────────────────────

describe('live engine — environment interface stage and engine-owned samples (§15, node)', () => {
  it('builds the interface first against the real server (smoke: missing field → nudge → OK), then hands notes + signatures to later prompts, restores edited samples and re-runs the smoke after a client change', async () => {
    const desk = await startDesk();
    fs.writeFileSync(path.join(ws, 'README.md'), `# Toy desk\n\n${DOCS_SENTENCE}\n`);
    const env = new FakeEnvironment();
    const controller = makeController({ environment: env });
    const run = makeRun(
      {
        feed: { kind: 'http', url: `${desk.origin}/api/state`, method: 'GET', headers: {}, body: null, jsonPath: 'tick' },
        intervalSeconds: 0.1,
      },
      { environment: [deskSpec(desk.origin)] },
    );
    const phaseDetails = new Set<string>();
    builder = async (call) => {
      phaseDetails.add(run.phaseDetail ?? '');
      if (calls.length === 1) {
        // stage 0: the interface prompt
        expect(call.title).toMatch(/setup$/);
        expect(call.text).toContain('Before any policy is written, the run needs an INTERFACE to its environment');
        expect(call.text).toContain(`The environment's HTTP API is at ${desk.origin}`);
        expect(call.text).toContain('LOCALCLAUDE_ENV_URL');
        expect(call.text).toContain('`.mcp.json` and any `mcp-server.*` file');
        expect(call.text).toContain('If tools named `<server>__<tool>` are available to you in this session');
        expect(call.text).toContain('# Sample observations (as delivered by the feed)');
        expect(call.text).toContain('Write `.localclaude/live/env_client.mjs`');
        expect(call.text).toContain('Write `.localclaude/live/env_smoke.mjs`');
        expect(call.text).toContain('Write `.localclaude/live/ENVIRONMENT.md` (at most 2 KB');
        expect(call.text).toMatch(/Run the smoke: `[^`]*env_smoke\.mjs[^`]*`/);
        expect(call.text).toContain('## Honesty rules');
        // the smoke checks a field the state does not have → it fails
        writeEnvironmentInterfaceFiles(ws, 'node', { fields: ['tick.value', 'account.missing_field'] });
        return { reason: 'completed' };
      }
      if (calls.length === 2) {
        expect(call.text).toMatch(/^The environment smoke check failed: 3 of 4 checks passed — feed fields: missing field account\.missing_field\./);
        expect(call.text).toContain('do not weaken or remove the check');
        writeFile(layout().envSmoke, envSmokeSource('node', ['tick.value', 'account.cash']));
        return { reason: 'completed' };
      }
      if (call.text.includes('setting up a LIVE reinforcement run')) {
        // the interface is ready: the setup prompt carries ENVIRONMENT.md + signatures, not the docs
        expect(call.text).toContain('# Environment interface (built in setup — use it, do not rewrite it)');
        expect(call.text).toContain('reads `state()`, `positions()`; actions `buy()`');
        expect(call.text).toContain(`LOCALCLAUDE_ENV_URL (currently ${desk.origin})`);
        expect(call.text).toContain('Smoke check `.localclaude/live/env_smoke.mjs`: OK');
        expect(call.text).toContain('state()\npositions()\nbuy(side, amount, source)');
        expect(call.text).toContain('ENV-NOTES-MARKER: the state has `tick.t`');
        expect(call.text).toContain('The project docs (README*, docs/*, the API help endpoint, the MCP server source) stay readable');
        expect(call.text).not.toContain(DOCS_SENTENCE);
        expect(call.text).not.toContain('Before writing code, read this project\'s own rules and docs — README*');
        expect(call.text).toContain('(the run keeps its own copy — do not edit them)');
        expect(call.text).toContain('Environment smoke check (read-only, run it after any change to the env client)');
        writeRewardFiles();
        writePolicy(1, ECHO_ENV_POLICY, 'always up');
        return { reason: 'completed' };
      }
      if (call.text.includes('Build policy version 2')) {
        expect(call.text).toContain('# Environment interface (built in setup — use it, do not rewrite it)');
        expect(call.text).toContain('ENV-NOTES-MARKER');
        expect(call.text).not.toContain(DOCS_SENTENCE);
        expect(call.text).toContain('You may ADD read functions to `.localclaude/live/env_client.mjs`');
        // the builder "helps" the samples along and extends the client with a read function
        fs.writeFileSync(layout().samples, '{"t":0,"value":99}\n');
        writeFile(layout().envClient, envClientSource('node', { extraRead: 'trades' }));
        writePolicy(2, policySource('node', 'momentum'), 'momentum');
        return { reason: 'completed' };
      }
      throw new Error(`unexpected builder prompt: ${call.text.slice(0, 120)}`);
    };

    await controller.start(run.id);
    await waitLive(run);
    // interface prompt, smoke reminder and setup prompt — one child session, in that order
    expect(calls).toHaveLength(3);
    expect(new Set(calls.map((c) => c.sessionId)).size).toBe(1);
    expect(calls[0].opts?.permissionMode).toBe('bypass');
    expect(phaseDetails.has('Building the environment interface')).toBe(true);
    expect(run.live!.environmentInterface).toMatchObject({
      clientPath: '.localclaude/live/env_client.mjs',
      notesPath: '.localclaude/live/ENVIRONMENT.md',
      smokeOk: true,
      smokeDetail: '4 of 4 checks passed',
      summary: expect.stringMatching(/^ENV-NOTES-MARKER: the state has `tick\.t`/),
    });
    expect(eventsOf(run, 'phase')).toContainEqual('Environment interface ready: 2 reads (state, positions), 1 action (buy), smoke OK');
    // the smoke ran read-only against the real server with the "smoke" source tag; only the validation call reached /api/buy
    expect(desk.buys.every((b) => b.amount === 0 && b.source === 'smoke')).toBe(true);
    expect(desk.buys.length).toBeGreaterThanOrEqual(2);
    // engine-owned samples: mirrored with a hash, the dry run read the engine copy
    const engineSamples = path.join(dataDir, 'reinforce', run.id, 'samples.jsonl');
    expect(fs.existsSync(engineSamples)).toBe(true);
    expect(fs.readFileSync(path.join(dataDir, 'reinforce', run.id, 'samples.sha256'), 'utf8').trim()).toMatch(/^[0-9a-f]{64}$/);
    expect(fs.readFileSync(engineSamples, 'utf8')).toBe(fs.readFileSync(layout().samples, 'utf8'));
    // the champion runner got LOCALCLAUDE_ENV_URL
    await until(() => run.live!.recentSteps.length > 0, 30_000, 'first step');
    expect(run.live!.recentSteps[0].action).toMatchObject({ envUrl: desk.origin });
    // the version record and the thread policy entry carry the measured figures under the builder's report
    const v1 = versionOf(run, 1)!;
    expect(v1.summary).toMatch(/Verified by the run: reward tests 2 of 2 passed · dry run scored 19 of 20 \(reward delay 1\) · \d+ distinct reward totals? · 19 hold rewards: .* · no trade rewards · 0 trades in 20 decisions, 20 explained\.$/);
    expect(policyEntries(run).find((e) => e.version === 1 && e.status === 'champion')!.text).toContain('Verified by the run: reward tests 2 of 2 passed');
    // the operator brief has one line about the interface
    const brief = buildRunBrief(run, { states: [], now: Date.now() });
    expect(brief).toMatch(/- Environment interface: `\.localclaude\/live\/env_client\.mjs` \+ `\.localclaude\/live\/ENVIRONMENT\.md` · smoke OK \(.*\) — 4 of 4 checks passed · ENV-NOTES-MARKER/);

    await until(() => run.live!.metrics.steps >= 120 && rewarded(run) >= 119, 60_000, 'observations');
    const interfaceAtBefore = run.live!.environmentInterface!.at;
    await controller.learnNow(run.id);
    await until(() => !run.live!.learning && ['rejected', 'champion'].includes(versionOf(run, 2)?.status ?? ''), 90_000, 'v2 evaluated');
    // the edited samples were restored from the engine copy, with a thread note
    expect(fs.readFileSync(layout().samples, 'utf8')).toBe(fs.readFileSync(engineSamples, 'utf8'));
    expect(eventsOf(run, 'error')).toContainEqual(expect.stringMatching(/^Restored the sample observations — they are not meant to be edited \(the builder changed \.localclaude\/live\/sample_observations\.jsonl/));
    // the changed client re-ran the smoke
    expect(eventsOf(run, 'phase')).toContainEqual(expect.stringMatching(/^The builder changed \.localclaude\/live\/env_client\.mjs — smoke re-run: OK \(4 of 4 checks passed\)\./));
    expect(run.live!.environmentInterface!.at).toBeGreaterThanOrEqual(interfaceAtBefore);
    expect(run.live!.environmentInterface!.smokeOk).toBe(true);
    await controller.stop(run.id);
  }, 180_000);

  it('fails the setup attempt when the smoke keeps failing after the reminders (autopilot retries with the reason)', async () => {
    const desk = await startDesk();
    const controller = makeController({ environment: new FakeEnvironment() }, { deliverableNudges: 1, retryBackoffMs: [200, 200] });
    const run = makeRun(
      { feed: { kind: 'http', url: `${desk.origin}/api/state`, method: 'GET', headers: {}, body: null, jsonPath: 'tick' }, intervalSeconds: 0.1 },
      { environment: [deskSpec(desk.origin)] },
    );
    builder = async (call) => {
      if (calls.length <= 2) {
        writeEnvironmentInterfaceFiles(ws, 'node', { fields: ['tick.nope'] });
        return { reason: 'completed' };
      }
      if (calls.length === 3) {
        // attempt 2: the interface files exist and fail their smoke → the prompt says so
        expect(call.text).toMatch(/^# Previous attempt failed \(this is attempt 2\)\nThe environment smoke check failed: 3 of 4 checks passed — feed fields: missing field tick\.nope/);
        expect(call.text).toContain('# The last smoke run failed');
        expect(call.text).toContain('`.localclaude/live/env_client.mjs` exists — read it and fix / extend it instead of starting over.');
        writeFile(layout().envSmoke, envSmokeSource('node', ['tick.value']));
        return { reason: 'completed' };
      }
      if (call.text.includes('setting up a LIVE reinforcement run')) {
        writeRewardFiles();
        writePolicy(1, ECHO_ENV_POLICY, 'always up');
        return { reason: 'completed' };
      }
      throw new Error(`unexpected builder prompt: ${call.text.slice(0, 120)}`);
    };
    await controller.start(run.id);
    await until(() => run.autopilotState?.retries.setup === 1, 60_000, 'first setup failure');
    expect(versionOf(run, 1)).toMatchObject({ status: 'failed', error: expect.stringMatching(/^The environment smoke check failed: 3 of 4 checks passed/) });
    expect(run.live!.environmentInterface).toMatchObject({ smokeOk: false, smokeDetail: expect.stringContaining('missing field tick.nope') });
    await waitLive(run);
    expect(calls).toHaveLength(4);
    expect(run.live!.environmentInterface!.smokeOk).toBe(true);
    await controller.stop(run.id);
  }, 150_000);

  it('runs the dry run with the declared delay, probes amplified samples before blocking a policy that never trades, and appends the figures', async () => {
    const controller = makeController();
    const run = makeRun({ objective: 'trade the sine wave: buy when it will rise' });
    appendObservations(20);
    builder = async (call) => {
      if (calls.length === 1) {
        writeRewardFiles(delayedRewardSource('node', 60));
        writePolicy(1, thresholdPolicy('val'), 'threshold on a field the feed does not deliver');
        return { reason: 'completed' };
      }
      if (calls.length === 2) {
        // §17.3: a policy whose signals never change and that never trades is a blocking problem, not a quality note
        expect(call.text).toMatch(/^The automatic verification of your setup failed:/);
        expect(call.text).toContain('On the 20 observations the feed really delivers, every signal the policy reports stays the same (val = 0, threshold = 5) and it never trades');
        expect(call.text).toContain('Amplified copies of the observations did not make it trade either');
        expect(call.text).toMatch(/numeric fields ×3: 0 trades; numeric fields ×−3: 0 trades; largest field pushed past the THRESHOLDS values \(no observation field matches val\): 0 trades; largest field pushed past the THRESHOLDS values \(no observation field matches val\), negative: 0 trades/);
        expect(call.text).toContain('Read the values where they really are');
        expect(call.text).toMatch(/The observations the feed delivers have these fields \(nested paths; arrays show their first element\): t = 19; value = -?\d/);
        expect(call.text).toContain('Never lower a threshold, edit the sample observations or change a test just to satisfy a check');
        // the rendered dry-run command carries the declared delay, not the configured 1
        expect(call.text).toMatch(/dryrun\.mjs[^\n]* --delay 60 /);
        expect(call.text).not.toMatch(/dryrun\.mjs[^\n]* --delay 1 /);
        writePolicy(1, thresholdPolicy('value'), 'threshold on the value');
        return { reason: 'completed' };
      }
      throw new Error(`unexpected builder prompt: ${call.text.slice(0, 120)}`);
    };
    await controller.start(run.id);
    await waitLive(run);
    expect(calls).toHaveLength(2);
    // the second verification: plain samples still never trade, but the amplified ones do → no warning, no quality note
    expect(eventsOf(run, 'error')).toEqual([]);
    const v1 = versionOf(run, 1)!;
    expect(v1.status).toBe('champion');
    expect(v1.summary).toContain('Verified by the run: reward tests 2 of 2 passed · dry run scored 0 of 20 (reward delay 60, declared by the reward module) · 0 trades in 20 decisions, 20 explained · probe with amplified signals: numeric fields ×3 → 0 trades; numeric fields ×−3 → 0 trades; value pushed past the THRESHOLDS values → 20 trades; value pushed past the THRESHOLDS values, negative → 0 trades.');
    expect(eventsOf(run, 'phase')).toContainEqual(expect.stringMatching(/^Dry run of v1: scored 0 of 20 — the reward delay of 60 steps \(declared by the reward module\) exceeds the 20 sample observations/));
    expect(run.autopilotState?.declaredRewardDelay).toBe(60);
    await controller.stop(run.id);
  }, 150_000);
});

describe('live engine — the run records its own samples (SPEC-PHASE3.md §17.1, node)', () => {
  /** A node feed adapter that prints the desk's /api/state every LOCALCLAUDE_INTERVAL_SECONDS. */
  const DESK_FEED = [
    "const url = `${process.env.LOCALCLAUDE_ENV_URL}/api/state`;",
    'const every = Number(process.env.LOCALCLAUDE_INTERVAL_SECONDS || 1) * 1000;',
    'for (;;) {',
    '  try {',
    '    const res = await fetch(url);',
    "    process.stdout.write(JSON.stringify(await res.json()) + '\\n');",
    '  } catch (err) {',
    "    process.stderr.write(String(err) + '\\n');",
    '  }',
    '  await new Promise((resolve) => setTimeout(resolve, every));',
    '}',
    '',
  ].join('\n');

  /** The toy reward, reading the value where the desk puts it (tick.value) and where the toy reward tests do (value). */
  const DESK_REWARD = [
    'const valueOf = (o) => (o && o.tick && typeof o.tick.value === "number" ? o.tick.value : o && o.value);',
    'export function reward(history, t) {',
    '  const step = history[t];',
    '  const later = history[history.length - 1];',
    '  if (typeof valueOf(step.observation) !== "number") throw new Error("value missing");',
    '  const wentUp = valueOf(later.observation) >= valueOf(step.observation);',
    "  const ok = ((step.action && step.action.direction) === 'up') === wentUp;",
    '  return { breakdown: { correct: ok ? 1 : 0, wrong: ok ? 0 : 1 } };',
    '}',
    '',
  ].join('\n');

  /** Trades when tick.value clears 0 — the field the adapter really prints. */
  const TICK_VALUE_POLICY = [
    'export const THRESHOLDS = { value: 0 };',
    'export function createPolicy() {',
    '  let lastRound = null;',
    '  return {',
    '    act(observation) {',
    "      const v = observation && observation.tick && typeof observation.tick.value === 'number' ? observation.tick.value : 0;",
    '      const round = Math.floor(((observation && observation.tick && observation.tick.t) || 0) / 50);',
    '      const trade = v > THRESHOLDS.value && round !== lastRound; // one entry per round (§18.2)',
    '      if (trade) lastRound = round;',
    "      return { direction: trade ? 'up' : 'down', reasoning: trade ? 'value above 0 — buying' : 'value at or below 0 — holding', signals: { value: v, threshold: THRESHOLDS.value }, traded: trade };",
    '    },',
    '  };',
    '}',
    '',
  ].join('\n');

  it('sets samples from an earlier run aside, records the adapter\'s own samples and blocks a policy built for the old layout', async () => {
    const desk = await startDesk();
    const controller = makeController({ environment: new FakeEnvironment() }, { sampleObservations: 12 });
    const run = makeRun(
      { objective: 'trade the sine wave: buy when it will rise', feed: { kind: 'agent_built', description: 'the toy desk state' }, intervalSeconds: 0.2 },
      { environment: [deskSpec(desk.origin)] },
    );
    // an earlier run left samples in an older layout, and its (still working) environment interface
    const OLD_SAMPLES = '{"level":7,"t":0}\n{"level":9,"t":1}\n';
    writeFile(layout().samples, OLD_SAMPLES);
    writeEnvironmentInterfaceFiles(ws, 'node', { fields: ['tick.value', 'account.cash'] });
    builder = async (call) => {
      if (calls.length === 1) {
        expect(call.text).toContain('setting up a LIVE reinforcement run');
        expect(call.text).toContain('never copy an older file or write observations by hand');
        expect(call.text).toContain('Check `signalStats` in the result');
        expect(fs.existsSync(layout().samples)).toBe(false);
        writeFile(layout().feed, DESK_FEED);
        writeRewardFiles(DESK_REWARD);
        // written for the old layout: reads `level`, which the adapter never prints
        writePolicy(1, thresholdPolicy('level'), 'threshold on level');
        // and the old samples copied back — never adopted as the run's samples
        fs.writeFileSync(layout().samples, OLD_SAMPLES);
        return { reason: 'completed' };
      }
      if (calls.length === 2) {
        expect(call.text).toMatch(/^The automatic verification of your setup failed:/);
        expect(call.text).toContain('On the 12 observations the feed really delivers, every signal the policy reports stays the same (level = 0, threshold = 5) and it never trades');
        expect(call.text).toMatch(/tick\.t = \d+; tick\.value = -?\d/);
        writePolicy(1, TICK_VALUE_POLICY, 'threshold on tick.value');
        return { reason: 'completed' };
      }
      throw new Error(`unexpected builder prompt: ${call.text.slice(0, 120)}`);
    };

    await controller.start(run.id);
    await waitLive(run);
    expect(calls).toHaveLength(2);
    const engineDir = path.join(dataDir, 'reinforce', run.id);
    const setAside = fs.readdirSync(engineDir).filter((name) => /^samples-before-setup-\d+\.jsonl$/.test(name));
    expect(setAside).toHaveLength(1);
    expect(fs.readFileSync(path.join(engineDir, setAside[0]), 'utf8')).toBe(OLD_SAMPLES);
    expect(eventsOf(run, 'phase')).toContainEqual(expect.stringMatching(/^Moved the sample observations found in \.localclaude\/live\/sample_observations\.jsonl aside/));
    expect(eventsOf(run, 'phase')).toContainEqual(expect.stringMatching(/^Recorded 12 sample observations from the feed adapter/));
    // the samples are what the adapter printed, in the live layout — and the engine owns them
    const rows = readSampleRows(layout().samples);
    expect(rows).toHaveLength(12);
    expect(rows[0]).toMatchObject({ tick: { t: expect.any(Number), value: expect.any(Number) } });
    expect(fs.readFileSync(path.join(engineDir, 'samples.jsonl'), 'utf8')).toBe(fs.readFileSync(layout().samples, 'utf8'));
    expect(versionOf(run, 1)!.status).toBe('champion');
    // the dry runs and the probe never reached the desk's order endpoint (only the smoke's validation calls did)
    expect(desk.buys.every((b) => b.source === 'smoke')).toBe(true);
    await controller.stop(run.id);
  }, 150_000);
});

// ───────────────────────────── harness: env_smoke ─────────────────────────────

describe.for(pythonAvailable ? (['node', 'python'] as const) : (['node'] as const))('runEnvSmoke (%s)', (runtime: LiveRuntime) => {
  it('parses the result line of a read-only smoke against a real server; a missing field fails it', async () => {
    const desk = await startDesk();
    const dir = path.join(tmp, `smoke-${runtime}`);
    const ext = runtime === 'python' ? 'py' : 'mjs';
    writeFile(path.join(dir, `env_client.${ext}`), envClientSource(runtime));
    writeFile(path.join(dir, `env_smoke.${ext}`), envSmokeSource(runtime, ['tick.value', 'account.cash']));
    const ok = await runEnvSmoke({ runtime, workspace: dir, script: path.join(dir, `env_smoke.${ext}`), timeoutMs: 60_000, env: { LOCALCLAUDE_ENV_URL: desk.origin, LOCALCLAUDE_SOURCE_TAG: 'smoke' } });
    expect(ok).toMatchObject({ ok: true, error: null, detail: '4 of 4 checks passed' });
    expect(ok.checks.map((c) => c.name)).toEqual(['state()', 'feed fields', 'positions()', 'buy() validation']);
    expect(ok.checks[3].detail).toBe('amount must be > 0');
    expect(desk.buys).toEqual([{ side: 'Up', amount: 0, source: 'smoke' }]);

    writeFile(path.join(dir, `env_smoke.${ext}`), envSmokeSource(runtime, ['tick.value', 'account.margin']));
    const failed = await runEnvSmoke({ runtime, workspace: dir, script: path.join(dir, `env_smoke.${ext}`), timeoutMs: 60_000, env: { LOCALCLAUDE_ENV_URL: desk.origin } });
    expect(failed.ok).toBe(false);
    expect(failed.error).toBeNull();
    expect(failed.detail).toMatch(/^3 of 4 checks passed — feed fields: .*missing field account\.margin/);

    // the wrong base URL: every read fails, the result still parses
    const down = await runEnvSmoke({ runtime, workspace: dir, script: path.join(dir, `env_smoke.${ext}`), timeoutMs: 60_000, env: { LOCALCLAUDE_ENV_URL: 'http://127.0.0.1:9' } });
    expect(down.ok).toBe(false);
    expect(down.checks.filter((c) => c.ok)).toHaveLength(0);

    // no result line at all
    writeFile(path.join(dir, `env_smoke.${ext}`), runtime === 'python' ? 'print("hello")\n' : "console.log('hello');\n");
    const none = await runEnvSmoke({ runtime, workspace: dir, script: path.join(dir, `env_smoke.${ext}`), timeoutMs: 60_000 });
    expect(none.ok).toBe(false);
    expect(none.error).toMatch(/produced no result/);
  }, 60_000);
});

// ───────────────────────────── trade probe helpers ─────────────────────────────

describe('trade probe helpers (§15.2)', () => {
  it('parses THRESHOLDS from Python and Node policies (nested values flattened)', () => {
    expect(parseThresholds('export const THRESHOLDS = { edge_pct: 3.0, nested: { min_rise: 0.05 } }; // entry\nexport function createPolicy() {}')).toEqual({ edge_pct: 3, min_rise: 0.05 });
    expect(parseThresholds('THRESHOLDS = {"edge_pct": 3.0, "hold_secs": 45}\n\nclass Policy:\n    pass\n')).toEqual({ edge_pct: 3, hold_secs: 45 });
    expect(parseThresholds('THRESHOLDS: dict = {"x": -2}')).toEqual({ x: -2 });
    expect(parseThresholds('SIGNAL_WEIGHTS = {"a": 1}')).toEqual({});
  });

  it('mutates numeric leaves (nested, arrays) but leaves ids and time fields alone', () => {
    const obs = { t: 3, at: 1700000000, order_id: 7, edge_pct: 1.1, book: { imbalance: 0.2, levels: [1, 2] }, side: 'Up' };
    expect(mapNumericLeaves(obs, (key, n) => (/^(?:t|at)$|_id$/.test(key) ? n : n * 2))).toEqual({
      t: 3,
      at: 1700000000,
      order_id: 7,
      edge_pct: 2.2,
      book: { imbalance: 0.4, levels: [2, 4] },
      side: 'Up',
    });
  });

  it('builds ×3, ×−3 and past-threshold variants; the threshold names pick the fields, else the largest field', () => {
    const rows = [
      { t: 1, at: 5, edge_pct: 1.1, book: { imbalance: 0.2 } },
      { t: 2, at: 6, edge_pct: -0.5, book: { imbalance: 0.1 } },
    ];
    const named = probeSampleVariants(rows, { edge_pct: 3 });
    expect(named.map((v) => v.name)).toEqual(['x3', 'x-3', 'past-thresholds', 'past-thresholds-negative']);
    expect(named[0].rows[0]).toMatchObject({ t: 1, at: 5, book: { imbalance: 0.6000000000000001 } });
    expect((named[0].rows[0] as { edge_pct: number }).edge_pct).toBeCloseTo(3.3);
    expect((named[1].rows[0] as { edge_pct: number }).edge_pct).toBeCloseTo(-3.3);
    expect(named[2].label).toBe('edge_pct pushed past the THRESHOLDS values');
    expect(named[2].rows).toEqual([
      { t: 1, at: 5, edge_pct: 7, book: { imbalance: 0.2 } },
      { t: 2, at: 6, edge_pct: 7, book: { imbalance: 0.1 } },
    ]);
    expect(named[3].rows[0]).toMatchObject({ edge_pct: -7 });

    // a threshold name with a pct / min affix still finds the field
    expect(probeSampleVariants(rows, { min_edge: 2 })[2].rows[0]).toMatchObject({ edge_pct: 5 });

    // no matching field: the largest non-time field goes past every threshold
    const largest = probeSampleVariants(rows, { val: 4 });
    expect(largest[2].label).toBe('largest field pushed past the THRESHOLDS values (no observation field matches val)');
    expect(largest[2].rows[0]).toMatchObject({ t: 1, at: 5, edge_pct: 9, book: { imbalance: 0.2 } });
    // no thresholds at all: ×10 of the largest field
    const none = probeSampleVariants(rows, {});
    expect(none[2].label).toBe('largest field ×10 (the policy declares no THRESHOLDS)');
    expect((none[2].rows[0] as { edge_pct: number }).edge_pct).toBeCloseTo(11);
    expect(probeSampleVariants([], { a: 1 })).toEqual([]);
  });

  it('reads plain observations and {seq, observation} rows from a samples file', () => {
    const file = path.join(tmp, 'samples.jsonl');
    fs.writeFileSync(file, '{"t":1,"value":0.5}\n\n{"seq":2,"at":1,"observation":{"t":2,"value":0.7}}\nnot json\n');
    expect(readSampleRows(file)).toEqual([
      { t: 1, value: 0.5 },
      { t: 2, value: 0.7 },
    ]);
    expect(readSampleRows(path.join(tmp, 'missing.jsonl'))).toEqual([]);
  });

  it('takes the first paragraph of ENVIRONMENT.md for the state summary', () => {
    expect(firstParagraph('# Title\n\nThe desk exposes\n`tick.value`.\n\n## Actions\n- buy')).toBe('The desk exposes `tick.value`.');
    expect(firstParagraph('# Only a heading\n')).toBe('');
    expect(firstParagraph(`${'x'.repeat(700)}`, 100)).toHaveLength(100);
  });
});

describe('live engine — the mission and position discipline at setup (SPEC-PHASE3.md §18, node)', () => {
  /** Answers the mission request with a real mission; every other call (reflection) with learnings. */
  function missionOllama(requests: OllamaChatRequest[]): OllamaClient {
    return {
      baseUrl: 'http://fake',
      version: async () => '0.0.0',
      listModels: async () => [],
      getModel: async () => null,
      chatStream: async function* () {},
      chat: async (req: OllamaChatRequest) => {
        const system = String(req.messages?.[0]?.content ?? '');
        const mission = system.includes('You write the MISSION');
        if (mission) requests.push(req);
        const value = mission
          ? {
              mission: 'Each 60-second round you may open at most ONE position: buy when the wave will rise — or skip the round.\nWait for the moment the value clears your threshold.',
              episodeSeconds: 60,
              maxEntriesPerEpisode: 1,
              presets: ['rising_wave: value above 0 and rising'],
            }
          : { learnings: ['Momentum works on a smooth wave.'], general: [false] };
        return { content: JSON.stringify(value), thinking: '', toolCalls: [], doneReason: 'stop', promptEvalCount: 1, evalCount: 1, evalDurationNs: 1 };
      },
    } as unknown as OllamaClient;
  }

  const PNL_REWARD = [
    'export function reward(history, t) {',
    '  const action = history[t].action || {};',
    '  const pnl = action.pnl ?? 0;',
    '  return { breakdown: { correct: pnl > 0 ? 1 : 0, wrong: pnl < 0 ? 1 : 0 } };',
    '}',
    '',
  ].join('\n');
  const PNL_TESTS = [
    'export function testWin(reward) {',
    "  const r = reward([{ seq: 1, observation: { value: 0 }, action: { direction: 'up', pnl: 5 } }, { seq: 2, observation: { value: 1 }, action: null }], 0).breakdown;",
    "  if (r.correct !== 1) throw new Error('win');",
    '}',
    'export function testLoss(reward) {',
    "  const r = reward([{ seq: 1, observation: { value: 0 }, action: { direction: 'up', pnl: -3 } }, { seq: 2, observation: { value: 1 }, action: null }], 0).breakdown;",
    "  if (r.wrong !== 1) throw new Error('loss');",
    '}',
    '',
  ].join('\n');
  /** Trades on every observation (the discipline problem), or once per 50 t-units. */
  function wavePolicy(oncePerRound: boolean): string {
    return [
      'export function createPolicy() {',
      '  let lastRound = null;',
      '  return {',
      '    act(observation) {',
      '      const round = Math.floor(observation.t / 50);',
      `      const trade = ${oncePerRound ? 'observation.value > -2 && round !== lastRound' : 'true'};`,
      '      if (trade) lastRound = round;',
      "      return { direction: 'up', reasoning: trade ? 'buying' : 'already in this round — holding', signals: { value: observation.value }, traded: trade };",
      '    },',
      '  };',
      '}',
      '',
    ].join('\n');
  }

  it('drafts the mission for a trading run, then blocks a reward that reads the outcome from the action and a policy that buys on every observation', async () => {
    const requests: OllamaChatRequest[] = [];
    const controller = makeController({ getOllama: () => missionOllama(requests) }, { setupRepairRounds: 2 });
    const run = makeRun({ objective: 'trade the sine wave: buy when it will rise' });
    appendObservations(20);
    builder = async (call) => {
      if (calls.length === 1) {
        expect(call.text).toContain('# Mission — always follow it (it overrides your own ideas)\nEach 60-second round you may open at most ONE position');
        expect(call.text).toContain('Presets to start from:\n- rising_wave: value above 0 and rising');
        expect(call.text).toContain('Limits: one round / episode lasts 60 s · at most 1 entry (new positions) per round.');
        expect(call.text).toContain('- POSITION DISCIPLINE: act() runs on EVERY observation');
        expect(call.text).toContain('- Score the DECISION at `history[t]` from the OBSERVATIONS');
        writeFile(layout().reward, PNL_REWARD);
        writeFile(layout().rewardTest, PNL_TESTS);
        writePolicy(1, wavePolicy(false), 'buys every observation');
        return { reason: 'completed' };
      }
      if (calls.length === 2) {
        expect(call.text).toMatch(/^The automatic verification of your setup failed:/);
        expect(call.text).toContain('The reward reads action.pnl — no action carries an outcome');
        writeRewardFiles();
        return { reason: 'completed' };
      }
      if (calls.length === 3) {
        expect(call.text).toMatch(/^The automatic verification of your setup failed:/);
        expect(call.text).toContain('The policy trades on 20 of 20 consecutive observations (about 4 s of data) — the mission allows one round / episode lasts 60 s · at most 1 entry (new positions) per round.');
        writePolicy(1, wavePolicy(true), 'one entry per round');
        return { reason: 'completed' };
      }
      throw new Error(`unexpected builder prompt: ${call.text.slice(0, 120)}`);
    };

    await controller.start(run.id);
    await waitLive(run);
    expect(calls).toHaveLength(3);
    expect(requests).toHaveLength(1);
    expect(run.config.live).toMatchObject({ episodeSeconds: 60, maxEntriesPerEpisode: 1, mission: expect.stringMatching(/^Each 60-second round/) });
    expect(eventsOf(run, 'phase')).toContainEqual('Mission drafted (judge:latest) — one round / episode lasts 60 s · at most 1 entry (new positions) per round.');
    const coordinator = threadEntries.filter(({ runId, entry }) => runId === run.id && entry.kind === 'coordinator').map(({ entry }) => (entry as { text: string }).text);
    expect(coordinator).toContainEqual(
      expect.stringMatching(/^I looked up how the environment works and wrote down the base every version works from\.\n\n\*\*Mission\*\*\nEach 60-second round/),
    );
    expect(versionOf(run, 1)!.status).toBe('champion');
    await controller.stop(run.id);
  }, 150_000);
});

describe('live engine — the facts behind a mission the user wrote (SPEC-PHASE3.md §19.1, node)', () => {
  it('keeps the user\'s mission word for word, looks up and checks the facts, and opens the change log', async () => {
    const requests: OllamaChatRequest[] = [];
    const ollama = {
      baseUrl: 'http://fake',
      version: async () => '0.0.0',
      listModels: async () => [],
      getModel: async () => null,
      chatStream: async function* () {},
      chat: async (req: OllamaChatRequest) => {
        const system = String(req.messages?.[0]?.content ?? '');
        const mission = system.includes('You write the MISSION');
        if (mission) requests.push(req);
        const value = mission
          ? {
              mission: 'A different mission the model would have written.',
              episodeSeconds: 60,
              maxEntriesPerEpisode: 1,
              presets: [],
              facts: [
                { text: 'The counter t goes up by one per observation.', source: 'observation t' },
                { text: 'Fees are 2% per trade.', source: 'the model' },
              ],
            }
          : { learnings: ['ok'], general: [false] };
        return { content: JSON.stringify(value), thinking: '', toolCalls: [], doneReason: 'stop', promptEvalCount: 1, evalCount: 1, evalDurationNs: 1 };
      },
    } as unknown as OllamaClient;
    const controller = makeController({ getOllama: () => ollama });
    const MINE = 'Buy once per round when the wave clearly rises, otherwise skip the round.';
    const run = makeRun({ objective: 'trade the sine wave: buy when it will rise', mission: MINE });
    appendObservations(20);
    builder = async (call) => {
      expect(call.text).toContain(`# Mission — always follow it (it overrides your own ideas)\n${MINE}`);
      expect(call.text).toContain('- ✓ The counter t goes up by one per observation. (observation t)');
      expect(call.text).toContain('- ? Fees are 2% per trade. (the model)');
      writeRewardFiles();
      writePolicy(
        1,
        [
          'export function createPolicy() {',
          '  let lastRound = null;',
          '  return {',
          '    act(o) {',
          '      const round = Math.floor(o.t / 50);',
          '      const trade = o.value > -2 && round !== lastRound;',
          '      if (trade) lastRound = round;',
          "      return { direction: 'up', reasoning: trade ? 'buying' : 'holding', signals: { value: o.value }, traded: trade };",
          '    },',
          '  };',
          '}',
          '',
        ].join('\n'),
        'once per round',
      );
      return { reason: 'completed' };
    };

    await controller.start(run.id);
    await waitLive(run);
    expect(requests).toHaveLength(1);
    expect(String(requests[0].messages[1].content)).toContain(`# The mission the user wrote (return it word for word as "mission"`);
    const live = run.config.live!;
    expect(live.mission).toBe(MINE);
    expect(live).toMatchObject({ episodeSeconds: 60, maxEntriesPerEpisode: 1 });
    expect(live.baseFacts).toEqual([
      expect.objectContaining({ text: 'The counter t goes up by one per observation.', verified: true, evidencePath: 't' }),
      expect.objectContaining({ text: 'Fees are 2% per trade.', verified: false }),
    ]);
    const coordinator = threadEntries.filter(({ runId, entry }) => runId === run.id && entry.kind === 'coordinator').map(({ entry }) => (entry as { text: string }).text);
    expect(coordinator).toContainEqual(expect.stringMatching(/^I looked up how the environment works for your mission\. Your mission stays word for word\./));
    expect(run.live!.baseLog?.map((c) => [c.field, c.by])).toEqual([
      ['episodeSeconds', 'run (looked up the facts behind your mission)'],
      ['maxEntriesPerEpisode', 'run (looked up the facts behind your mission)'],
      ['baseFacts', 'run (looked up the facts behind your mission)'],
    ]);
    await controller.stop(run.id);
  }, 150_000);
});
