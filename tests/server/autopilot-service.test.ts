import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { afterEach, beforeEach, describe, expect, it } from 'vitest';
import type { GlobalSettings, ReinforceRun, ServerEvent, SessionRuntimeState } from '../../src/shared/protocol';
import type { LiveFeedTestRequest, RewardRule } from '../../src/shared/reinforce';
import type { OllamaClient } from '../../src/server/ollama/types';
import { defaultSettings } from '../../src/server/config';
import { BOOT_LOG_FILE } from '../../src/server/reinforce/autopilot';
import { Git } from '../../src/server/reinforce/git';
import { ReinforceService } from '../../src/server/reinforce/service';
import { PAUSED_BY_RESTART_DETAIL, initialEngineState, initialLiveState } from '../../src/server/reinforce/store';
import { SessionStore } from '../../src/server/sessions/store';

/**
 * Boot auto-resume of AUTOPILOT runs (SPEC-PHASE3.md §13.1.4): runs that were running when the app closed come back
 * running with an `auto_resumed` event; a crash loop (3 server starts within 10 minutes) pauses them with a notice
 * instead; runs without autopilot stay paused. The LIVE controller is faked; GOAL runs use the real engine.
 */

type LiveFactory = ConstructorParameters<typeof ReinforceService>[1];
type LiveDepsArg = Parameters<LiveFactory>[0];

let tmp: string;
let ws: string;
let dataDir: string;
let settings: GlobalSettings;
let sessions: SessionStore;
let events: ServerEvent[];
let service: ReinforceService | null;
let live: ReturnType<typeof fakeLive>;

function fakeLive() {
  const calls: unknown[][] = [];
  let deps: LiveDepsArg | null = null;
  /** runs with an active (fake) engine — paused like the real engines when the service shuts down */
  const active = new Set<string>();
  const update = (runId: string, patch: Partial<ReinforceRun>) => {
    const run = deps!.getRun(runId)!;
    Object.assign(run, patch);
    deps!.saveRun(run);
  };
  return {
    calls,
    create(d: LiveDepsArg) {
      deps = d;
      return {
        start: async (id: string) => {
          calls.push(['start', id]);
          active.add(id);
          update(id, { status: 'running', phase: 'live', phaseDetail: null });
        },
        pause: async (id: string) => {
          active.delete(id);
          update(id, { status: 'paused', phase: 'paused', phaseDetail: 'Paused — the feed is off and the policy state is saved.' });
        },
        resume: async (id: string) => {
          calls.push(['resume', id]);
          active.add(id);
          update(id, { status: 'running', phase: 'live', phaseDetail: null });
        },
        stop: async (id: string) => {
          active.delete(id);
          update(id, { status: 'stopped', phase: 'done' });
        },
        learnNow: async () => undefined,
        promote: async () => undefined,
        rollback: async () => undefined,
        approveReward: async () => undefined,
        updateRules: async (_id: string, _rules: RewardRule[]) => undefined,
        steps: async (_id: string, offset: number, limit: number) => ({ offset, limit, total: 0, steps: [] }),
        testFeed: async (_req: LiveFeedTestRequest) => ({ ok: true, observations: [], error: null, elapsedMs: 1 }),
        recover: (run: ReinforceRun) => {
          calls.push(['recover', run.id]);
          if (run.status === 'running') {
            run.status = 'paused';
            run.phase = 'paused';
            run.phaseDetail = 'Paused because Somnus AI DevTool closed while the run was active.';
          }
          return run;
        },
        shutdown: async () => {
          // like LiveRunEngine.halt('shutdown'): active runs pause with the restart marker
          for (const id of [...active]) {
            calls.push(['shutdown', id]);
            update(id, { status: 'paused', phase: 'paused', phaseDetail: PAUSED_BY_RESTART_DETAIL });
          }
          active.clear();
        },
        rewardSource: async () => ({ files: [] }),
        isActive: (id: string) => deps!.getRun(id)?.status === 'running',
        resetBudget: async () => ({ ok: true, detail: 'Paper budget reset.' }),
        decideBaseProposal: async () => {
          throw new Error('not used in this test');
        },
      };
    },
  };
}

const idle = (sessionId: string): SessionRuntimeState => ({ sessionId, running: false, status: 'idle', statusDetail: null, pendingPermission: null, pendingQuestion: null, startedAt: null });

function startService(): ReinforceService {
  live = fakeLive();
  const globalConfig = path.join(tmp, 'gitconfig');
  fs.writeFileSync(globalConfig, '');
  const failingOllama = {
    baseUrl: 'http://fake',
    version: async () => '0',
    listModels: async () => [],
    getModel: async () => null,
    chatStream: async function* () {},
    chat: async () => {
      throw new Error('offline');
    },
  } as unknown as OllamaClient;
  service = new ReinforceService(
    {
      dataDir,
      sessions,
      runs: {
        runAndWait: async () => ({ reason: 'completed' }),
        abort: () => false,
        forceStop: () => false,
        isRunning: () => false,
        getState: idle,
      },
      getOllama: () => failingOllama,
      getSettings: () => settings,
      broadcast: (e) => events.push(e),
      git: new Git({ env: { GIT_CONFIG_GLOBAL: globalConfig, GIT_CONFIG_NOSYSTEM: '1', GIT_CEILING_DIRECTORIES: tmp } }),
      processes: {
        start: () => {
          throw new Error('unused');
        },
        get: () => undefined,
        waitFor: async () => 'exited',
        waitForQuiet: async () => 'exited',
        readOutput: () => '',
        stop: async () => undefined,
        stopAllForSession: async () => undefined,
      },
      browser: null,
      vision: null,
      guardCommand: async () => null,
      broadcastIntervalMs: 5,
      saveDebounceMs: 5,
      stopWaitMs: 2000,
      permissionPollMs: 10,
      registerTools: false,
    },
    (d) => live.create(d),
  );
  service.load();
  return service;
}

function storedRun(id: string, over: Record<string, unknown>): void {
  const dir = path.join(dataDir, 'reinforce');
  fs.mkdirSync(dir, { recursive: true });
  const run = {
    id,
    title: 'Stored',
    createdAt: 1,
    updatedAt: 1,
    status: 'running',
    phase: 'live',
    phaseDetail: null,
    branch: null,
    iterations: [],
    bestIteration: null,
    bestScore: null,
    learnings: [],
    stopReason: null,
    thread: [{ id: 'e1', at: 1, kind: 'event', event: 'started', text: 'Run started.' }],
    ...over,
  };
  fs.writeFileSync(path.join(dir, `${id}.json`), JSON.stringify({ version: 1, run, engine: initialEngineState() }));
}

const liveConfig = (autopilot: boolean) => ({
  kind: 'live',
  goal: 'Learn to predict the next tick',
  workspace: ws,
  builderModel: 'coder:latest',
  yolo: true,
  autopilot,
  live: {
    objective: 'Learn to predict the next tick',
    feed: { kind: 'poll_command', command: 'python feed.py' },
    intervalSeconds: 2,
    rewardRules: [{ sign: '+', description: 'right' }],
  },
});

function threadEvents(run: ReinforceRun): string[] {
  return (run.thread ?? []).flatMap((e) => (e.kind === 'event' ? [e.event] : []));
}

function bootLog(): string {
  return path.join(dataDir, 'reinforce', BOOT_LOG_FILE);
}

beforeEach(() => {
  tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'lc-autopilot-service-'));
  ws = path.join(tmp, 'project');
  dataDir = path.join(tmp, 'data');
  fs.mkdirSync(ws);
  fs.mkdirSync(dataDir);
  settings = { ...defaultSettings(), defaultCodeModel: 'coder:latest' };
  sessions = new SessionStore(dataDir, { debounceMs: 5 });
  sessions.load();
  events = [];
  service = null;
});

afterEach(async () => {
  if (service) {
    const active = service.engine.activeRunIds();
    for (const id of active) service.engine.forceStop(id);
    for (const id of active) await service.engine.waitForIdle(id, 10_000);
    await service.shutdown();
  }
  await sessions.close();
  fs.rmSync(tmp, { recursive: true, force: true, maxRetries: 50, retryDelay: 100 });
});

describe('autopilot boot auto-resume (§13.1.4)', () => {
  it('brings a running autopilot LIVE run back as running with an auto_resumed event', async () => {
    storedRun('a'.repeat(16), { config: liveConfig(true), live: initialLiveState() });
    storedRun('b'.repeat(16), { config: liveConfig(false), live: initialLiveState() });
    const svc = startService();
    await svc.bootResumed;
    const resumed = svc.get('a'.repeat(16));
    expect(resumed.status).toBe('running');
    expect(resumed.autopilotState?.resumedOnBootAt).toEqual(expect.any(Number));
    // paused by the restart, resumed by autopilot, acting again — and no second "resumed" event from the status sync
    expect(threadEvents(resumed)).toEqual(['started', 'paused', 'auto_resumed', 'phase']);
    const auto = resumed.thread!.find((e) => e.kind === 'event' && e.event === 'auto_resumed');
    expect(auto && 'text' in auto ? auto.text : '').toMatch(/Resumed automatically after Somnus AI DevTool restarted/);
    expect(live.calls).toEqual([
      ['recover', 'a'.repeat(16)],
      ['recover', 'b'.repeat(16)],
      ['resume', 'a'.repeat(16)],
    ]);
    // without autopilot the run stays paused, as before
    const paused = svc.get('b'.repeat(16));
    expect(paused.status).toBe('paused');
    expect(paused.autopilotState?.resumedOnBootAt ?? null).toBeNull();
    expect(threadEvents(paused)).toEqual(['started', 'paused']);
    expect(JSON.parse(fs.readFileSync(bootLog(), 'utf8')).boots).toHaveLength(1);
  });

  it('resumes runs the previous instance paused for its own clean shutdown, without counting that restart as a crash', async () => {
    storedRun('a'.repeat(16), { config: liveConfig(true), live: initialLiveState() });
    storedRun('b'.repeat(16), { config: liveConfig(false), live: initialLiveState() });
    const first = startService();
    await first.bootResumed;
    expect(first.get('a'.repeat(16)).status).toBe('running');
    // the user closes the app in the evening: the engines pause their runs with the restart marker
    await first.shutdown();
    service = null;
    expect(live.calls).toContainEqual(['shutdown', 'a'.repeat(16)]);
    const file = path.join(dataDir, 'reinforce', `${'a'.repeat(16)}.json`);
    expect(JSON.parse(fs.readFileSync(file, 'utf8')).run).toMatchObject({ status: 'paused', phaseDetail: PAUSED_BY_RESTART_DETAIL });
    expect(JSON.parse(fs.readFileSync(bootLog(), 'utf8'))).toMatchObject({ boots: [expect.any(Number)], cleanShutdownAt: expect.any(Number) });

    // … and opens it in the morning: the run is running again, with a second auto_resumed event
    const second = startService();
    await second.bootResumed;
    const resumed = second.get('a'.repeat(16));
    expect(resumed.status).toBe('running');
    expect(threadEvents(resumed).filter((e) => e === 'auto_resumed')).toHaveLength(2);
    expect(live.calls).toEqual([
      ['recover', 'a'.repeat(16)],
      ['recover', 'b'.repeat(16)],
      ['resume', 'a'.repeat(16)],
    ]);
    // the run without autopilot stays paused; a clean restart is not a crash (still one unclean start in the log)
    expect(second.get('b'.repeat(16)).status).toBe('paused');
    expect(JSON.parse(fs.readFileSync(bootLog(), 'utf8'))).toMatchObject({ boots: [expect.any(Number)], cleanShutdownAt: null });
  });

  it('pauses with a notice instead when the server restarted 3 times within 10 minutes', async () => {
    storedRun('a'.repeat(16), { config: liveConfig(true), live: initialLiveState() });
    fs.mkdirSync(path.join(dataDir, 'reinforce'), { recursive: true });
    const now = Date.now();
    fs.writeFileSync(bootLog(), JSON.stringify({ boots: [now - 5 * 60_000, now - 60_000] }));
    const svc = startService();
    await svc.bootResumed;
    const run = svc.get('a'.repeat(16));
    expect(run.status).toBe('paused');
    expect(run.phaseDetail).toMatch(/^Not resumed automatically: Somnus AI DevTool started 3 times within 10 min — press START to continue\./);
    const notice = run.thread!.find((e) => e.kind === 'event' && e.event === 'error');
    expect(notice && 'text' in notice ? notice.text : '').toMatch(/crash-loop guard/);
    expect(threadEvents(run)).not.toContain('auto_resumed');
    expect(live.calls).toEqual([['recover', 'a'.repeat(16)]]);
    expect(JSON.parse(fs.readFileSync(bootLog(), 'utf8')).boots).toHaveLength(3);
  });

  it('resumes a running autopilot GOAL run through the goal engine', async () => {
    storedRun('c'.repeat(16), {
      phase: 'planning',
      config: {
        goal: 'Build a status page',
        workspace: ws,
        builderModel: 'coder:latest',
        yolo: true,
        autopilot: true,
        checks: [{ id: 'j', kind: 'judge', label: 'Meets the goal', rubric: 'Does it?' }],
      },
    });
    const svc = startService();
    await svc.bootResumed;
    const id = 'c'.repeat(16);
    const run = svc.get(id);
    expect(run.status).toBe('running');
    expect(threadEvents(run).slice(0, 3)).toEqual(['started', 'paused', 'auto_resumed']);
    expect(threadEvents(run)).not.toContain('resumed');
    expect(run.autopilotState?.resumedOnBootAt).toEqual(expect.any(Number));
    expect(svc.engine.isActive(id)).toBe(true);
    svc.engine.forceStop(id);
    expect(svc.get(id).status).toBe('stopped');
    await svc.engine.waitForIdle(id, 10_000);
  }, 30_000);
});

describe('run chat questions are not builder work', () => {
  it('keeps a plain question out of the pending instructions and lets the operator drop one with run_control', async () => {
    const svc = startService();
    const run = await svc.create({ config: liveConfig(true) });
    // a plain question: answered, never queued for the next improvement cycle
    await svc.postMessage(run.id, { text: 'What signals does the current policy use and has anything traded since my last instruction?' });
    await svc.operatorIdle(run.id);
    expect(svc.get(run.id).pendingInstructions).toEqual([]);
    expect(svc.get(run.id).thread!.filter((e) => e.kind === 'user')).toHaveLength(1);
    // an instruction is queued — and the operator can drop it when it decides the message needs no builder work
    await svc.postMessage(run.id, { text: 'Only buy after a clear rise.' });
    await svc.operatorIdle(run.id);
    expect(svc.get(run.id).pendingInstructions!.map((p) => p.text)).toEqual(['Only buy after a clear rise.']);
    const dropped = await svc.control(run.id, 'drop_instruction', null);
    expect(dropped.content).toMatch(/^Dropped the waiting instruction "Only buy after a clear rise\." — it is answered here and not handed to the next improvement cycle/);
    expect(svc.get(run.id).pendingInstructions).toEqual([]);
    expect((await svc.control(run.id, 'drop_instruction', null)).content).toMatch(/^No instruction is waiting/);
  });
});

describe('autopilot state is visible from the start (§13)', () => {
  it('initializes autopilotState when an autopilot run starts and when autopilot is turned on later', async () => {
    const svc = startService();
    const auto = await svc.create({ config: liveConfig(true), start: true });
    expect(auto.status).toBe('running');
    expect(auto.autopilotState).toEqual({
      retries: {},
      nextRetryAt: null,
      nextRetryReason: null,
      lastSelfHealAt: null,
      lastSelfHealText: null,
      resumedOnBootAt: null,
      fallbackBuilderModel: null,
      declaredRewardDelay: null,
    });

    const ws2 = path.join(tmp, 'project2');
    fs.mkdirSync(ws2);
    const manual = await svc.create({ config: { ...liveConfig(false), workspace: ws2 }, start: true });
    expect(manual.status).toBe('running');
    expect(manual.autopilotState).toBeUndefined();
    // autopilot is a hot field: switching it on for the running run makes the state visible right away
    const turnedOn = await svc.update(manual.id, { config: { autopilot: true } });
    expect(turnedOn.config.autopilot).toBe(true);
    expect(turnedOn.autopilotState).toEqual(expect.objectContaining({ retries: {}, nextRetryAt: null, declaredRewardDelay: null }));
  });
});
