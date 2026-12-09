import fs from 'node:fs';
import http from 'node:http';
import type { AddressInfo } from 'node:net';
import os from 'node:os';
import path from 'node:path';
import express from 'express';
import { afterEach, beforeEach, describe, expect, it } from 'vitest';
import type { GlobalSettings, ReinforceRun, SessionRuntimeState } from '../../src/shared/protocol';
import type { BaseProposal, LiveConfig } from '../../src/shared/reinforce';
import type { RunThreadEntry } from '../../src/shared/reinforceThread';
import { HOT_LIVE_FIELDS } from '../../src/shared/reinforceThread';
import { defaultSettings } from '../../src/server/config';
import type { OllamaClient } from '../../src/server/ollama/types';
import { errorHandler } from '../../src/server/security';
import { SessionStore } from '../../src/server/sessions/store';
import type { ToolContext } from '../../src/server/tools/types';
import { createLiveController } from '../../src/server/reinforce/live';
import {
  MAX_BASE_LOG,
  MAX_BASE_PROPOSALS,
  baseDecisionEvent,
  sanitizeBaseFacts,
  sanitizeBaseLog,
  sanitizeBaseProposals,
} from '../../src/server/reinforce/live/base';
import {
  normalizeLiveConfig as engineNormalizeLiveConfig,
  sanitizeStoredLiveConfig as engineSanitizeStoredLiveConfig,
  sanitizeStoredLiveState,
} from '../../src/server/reinforce/live/config';
import { operatorInstructions } from '../../src/server/reinforce/operator';
import { createReinforceRouter } from '../../src/server/reinforce/router';
import { BASE_LOCKED_NOTICE, createRunControlTools, type RunControlHost } from '../../src/server/reinforce/runControlTools';
import { ReinforceService } from '../../src/server/reinforce/service';
import { normalizeLiveState } from '../../src/server/reinforce/store';
import { CONFIG_FIELD_LABELS, LIVE_KEYS, appendThreadEntry, describeFieldChange, normalizeThreadEntry } from '../../src/server/reinforce/thread';
import { normalizeLiveConfig, sanitizeStoredLiveConfig } from '../../src/server/reinforce/validate';

/**
 * SPEC-PHASE3.md §19 — the base of a LIVE run (mission, round length, entries per round, base facts, reward rules):
 * normalization of baseFacts / baseLocked and the stored proposals / change log, the change log of the user's own
 * edits, the run operator's run_config turning base changes into proposals while the base is locked, and deciding
 * proposals through the controller + REST route (no active engine).
 */

const FEED = { kind: 'poll_command', command: 'python feed.py' } as const;
const BASE_CFG = { objective: 'trade the desk', feed: FEED, rewardRules: [] };

const fact = (over: Record<string, unknown> = {}) => ({
  id: 'round_length',
  text: 'One betting round lasts 300 s (5 minutes).',
  source: 'docs/PAPER_DESK_GUIDE.md',
  verified: true,
  evidencePath: 'config.roundSec',
  evidenceValue: 300,
  ...over,
});

const proposal = (over: Partial<BaseProposal> = {}): BaseProposal => ({
  id: 'bp_1',
  at: 10,
  by: 'reward audit',
  field: 'episodeSeconds',
  summary: 'Round length: 300 s → 900 s',
  reason: 'The observations say config.roundSec = 900.',
  proposed: 900,
  status: 'pending',
  decidedAt: null,
  ...over,
});

// ───────────────────────────── normalization ─────────────────────────────

describe('base facts and lock in the LIVE config', () => {
  it('defaults to no facts and a locked base; keeps usable facts and drops invalid entries', () => {
    expect(normalizeLiveConfig({ ...BASE_CFG })).toMatchObject({ baseFacts: null, baseLocked: true });
    const cfg = normalizeLiveConfig({
      ...BASE_CFG,
      baseLocked: false,
      baseFacts: [
        fact(),
        { text: '   ' },
        'junk',
        null,
        { id: 'round_length', text: '  At most   one entry per round. ', verified: 'yes', evidenceValue: { deep: 1 } },
        { text: 'x'.repeat(400), source: 's'.repeat(300) },
      ],
    });
    expect(cfg.baseLocked).toBe(false);
    expect(cfg.baseFacts).toEqual([
      fact(),
      { id: 'round_length_2', text: 'At most one entry per round.', source: 'you', verified: false, evidencePath: null, evidenceValue: null },
      { id: 'fact_3', text: expect.stringMatching(/^x{299}…$/), source: expect.stringMatching(/^s{199}…$/), verified: false, evidencePath: null, evidenceValue: null },
    ]);
    // idempotent (PATCH merges over the stored value and validates it again)
    expect(normalizeLiveConfig({}, cfg).baseFacts).toEqual(cfg.baseFacts);
    // at most 20 facts; an empty list stays empty; null clears
    expect(normalizeLiveConfig({ ...BASE_CFG, baseFacts: Array.from({ length: 25 }, (_, i) => ({ text: `fact ${i}` })) }).baseFacts).toHaveLength(20);
    expect(normalizeLiveConfig({ ...BASE_CFG, baseFacts: [] }).baseFacts).toEqual([]);
    expect(normalizeLiveConfig({ baseFacts: null }, cfg).baseFacts).toBeNull();
    for (const bad of [{ baseFacts: 'one fact' }, { baseFacts: { text: 'x' } }, { baseLocked: 'yes' }]) {
      expect(() => normalizeLiveConfig({ ...BASE_CFG, ...bad })).toThrow();
    }
  });

  it('is lenient for stored runs and mirrors the rules in the live engine config', () => {
    expect(sanitizeStoredLiveConfig({ ...BASE_CFG, baseFacts: 'x', baseLocked: 'no' }, '')).toMatchObject({ baseFacts: null, baseLocked: true });
    expect(sanitizeStoredLiveConfig({ ...BASE_CFG, baseFacts: [fact(), {}], baseLocked: false }, '')).toMatchObject({ baseFacts: [fact()], baseLocked: false });
    expect(engineNormalizeLiveConfig({ ...BASE_CFG })).toMatchObject({ baseFacts: null, baseLocked: true });
    expect(engineNormalizeLiveConfig({ ...BASE_CFG, baseFacts: [fact(), { text: '' }], baseLocked: false })).toMatchObject({ baseFacts: [fact()], baseLocked: false });
    expect(() => engineNormalizeLiveConfig({ ...BASE_CFG, baseFacts: 'x' })).toThrow(/baseFacts/);
    expect(() => engineNormalizeLiveConfig({ ...BASE_CFG, baseLocked: 1 })).toThrow(/baseLocked/);
    expect(engineSanitizeStoredLiveConfig({ ...BASE_CFG, baseFacts: 'x', baseLocked: 'x' })).toMatchObject({ baseFacts: null, baseLocked: true });
    expect(sanitizeBaseFacts(undefined)).toBeNull();
  });

  it('is a HOT field with labels for the run chat', () => {
    expect(HOT_LIVE_FIELDS).toEqual(expect.arrayContaining(['baseFacts', 'baseLocked', 'mission', 'episodeSeconds', 'maxEntriesPerEpisode', 'rewardRules']));
    expect(LIVE_KEYS).toEqual(expect.arrayContaining(['baseFacts', 'baseLocked']));
    expect(CONFIG_FIELD_LABELS['live.baseFacts']).toBe('Base facts');
    expect(CONFIG_FIELD_LABELS['live.baseLocked']).toBe('Base locked');
    const before = { kind: 'live', live: normalizeLiveConfig({ ...BASE_CFG }) } as unknown as ReinforceRun['config'];
    const after = { kind: 'live', live: normalizeLiveConfig({ ...BASE_CFG, baseFacts: [fact(), fact({ id: 'b' })], baseLocked: false }) } as unknown as ReinforceRun['config'];
    expect(describeFieldChange('live.baseFacts', before, after)).toBe('Base facts: none → 2 facts');
    expect(describeFieldChange('live.baseLocked', before, after)).toBe('Base locked: on → off');
  });
});

describe('stored base proposals and change log', () => {
  const log = { at: 5, field: 'mission', by: 'you', summary: 'Mission: (none) → Trade BTC.' };

  it('survive sanitizeStoredLiveState and store.normalizeLiveState; invalid entries are dropped', () => {
    const raw = {
      baseProposals: [proposal(), proposal({ id: 'bp_2', status: 'approved', decidedAt: 20, proposed: undefined }), { id: 'x', field: 'objective', status: 'pending' }, { id: 'y', field: 'mission', status: 'maybe' }, 'junk'],
      baseLog: [log, { at: 6, field: 'feed', by: 'you', summary: 'x' }, null],
    };
    for (const state of [sanitizeStoredLiveState(raw), normalizeLiveState(raw)]) {
      expect(state.baseProposals).toEqual([proposal(), proposal({ id: 'bp_2', status: 'approved', decidedAt: 20, proposed: null })]);
      expect(state.baseLog).toEqual([log]);
    }
    // older state has neither field
    expect('baseProposals' in sanitizeStoredLiveState({})).toBe(false);
    expect('baseLog' in normalizeLiveState({})).toBe(false);
    // a pending proposal never carries a decision time
    expect(sanitizeBaseProposals([proposal({ decidedAt: 99 })])![0].decidedAt).toBeNull();
  });

  it('keeps the newest 100 proposals and 200 log entries', () => {
    const many = Array.from({ length: MAX_BASE_PROPOSALS + 5 }, (_, i) => proposal({ id: `bp_${i}` }));
    const kept = sanitizeBaseProposals(many)!;
    expect(kept).toHaveLength(MAX_BASE_PROPOSALS);
    expect(kept[0].id).toBe('bp_5');
    const entries = sanitizeBaseLog(Array.from({ length: MAX_BASE_LOG + 3 }, (_, i) => ({ ...log, at: i })))!;
    expect(entries).toHaveLength(MAX_BASE_LOG);
    expect(entries[0].at).toBe(3);
    expect(normalizeLiveState({ baseLog: Array.from({ length: MAX_BASE_LOG + 3 }, (_, i) => ({ ...log, at: i })) }).baseLog).toHaveLength(MAX_BASE_LOG);
  });

  it('names the thread event of a decision (and the thread keeps rules events)', () => {
    expect(baseDecisionEvent(proposal(), 'approve')).toEqual({ event: 'config_changed', text: 'Approved base change from reward audit: Round length: 300 s → 900 s' });
    expect(baseDecisionEvent(proposal({ field: 'rewardRules' }), 'approve').event).toBe('rules_changed');
    for (const event of ['rules_changed', 'rules_derived', 'rebuilt']) {
      expect(normalizeThreadEntry({ kind: 'event', event, text: 'x', at: 1 })).toMatchObject({ kind: 'event', event, text: 'x' });
    }
    expect(baseDecisionEvent(proposal(), 'reject')).toEqual({ event: 'phase', text: 'Rejected base change from reward audit: Round length: 300 s → 900 s' });
  });

  it('tells the operator of a LIVE run that locked base changes become proposals', () => {
    const run = { title: 'Desk', config: { kind: 'live', workspace: 'C:\\x', yolo: true, autopilot: false } } as unknown as ReinforceRun;
    expect(operatorInstructions(run)).toContain('`run_config` only records changes of it as proposals for the user');
  });
});

// ───────────────────────────── service + controller + REST (no active engine) ─────────────────────────────

describe('the base of a LIVE run through the service', () => {
  let tmp: string;
  let dataDir: string;
  let ws: string;
  let sessions: SessionStore;
  let service: ReinforceService | null = null;
  let server: http.Server | null = null;
  let base: string;
  let settings: GlobalSettings;

  const offlineOllama = {
    baseUrl: 'http://fake',
    version: async () => '0',
    listModels: async () => [],
    getModel: async () => null,
    chatStream: async function* () {},
    chat: async () => {
      throw new Error('offline');
    },
  } as unknown as OllamaClient;

  const idle = (sessionId: string): SessionRuntimeState => ({
    sessionId,
    running: false,
    status: 'idle',
    statusDetail: null,
    pendingPermission: null,
    pendingQuestion: null,
    startedAt: null,
  });

  function makeService(): ReinforceService {
    const svc = new ReinforceService(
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
        getOllama: () => offlineOllama,
        getSettings: () => settings,
        broadcast: () => undefined,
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
        registerTools: false,
      },
      createLiveController,
    );
    svc.load();
    return svc;
  }

  async function listen(svc: ReinforceService): Promise<void> {
    const app = express();
    app.use('/api', express.json(), createReinforceRouter(svc));
    app.use(errorHandler);
    server = http.createServer(app);
    await new Promise<void>((resolve) => server!.listen(0, '127.0.0.1', resolve));
    base = `http://127.0.0.1:${(server!.address() as AddressInfo).port}/api`;
  }

  async function closeServer(): Promise<void> {
    if (server) await new Promise<void>((resolve) => server!.close(() => resolve()));
    server = null;
  }

  beforeEach(async () => {
    tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'lc-live-base-'));
    dataDir = path.join(tmp, 'data');
    ws = path.join(tmp, 'project');
    fs.mkdirSync(dataDir);
    fs.mkdirSync(ws);
    settings = { ...defaultSettings(), defaultCodeModel: 'coder:latest' };
    sessions = new SessionStore(dataDir, { debounceMs: 5 });
    sessions.load();
    service = makeService();
    await listen(service);
  });

  afterEach(async () => {
    await closeServer();
    if (service) await service.shutdown();
    await sessions.close();
    service = null;
    fs.rmSync(tmp, { recursive: true, force: true, maxRetries: 20, retryDelay: 100 });
  });

  async function api<T = unknown>(method: string, url: string, body?: unknown): Promise<{ status: number; body: T }> {
    const res = await fetch(`${base}${url}`, {
      method,
      headers: body === undefined ? {} : { 'content-type': 'application/json' },
      body: body === undefined ? undefined : JSON.stringify(body),
    });
    const text = await res.text();
    return { status: res.status, body: (text ? JSON.parse(text) : null) as T };
  }

  async function createLive(live: Partial<LiveConfig> = {}): Promise<ReinforceRun> {
    const created = await api<ReinforceRun>('POST', '/reinforce', {
      config: {
        kind: 'live',
        workspace: ws,
        live: {
          objective: 'Learn to trade the 5-minute BTC rounds of the paper desk',
          feed: FEED,
          intervalSeconds: 5,
          rewardRules: [{ id: 'profit', sign: '+', description: 'the trade made money' }],
          ...live,
        },
      },
    });
    expect(created.status).toBe(200);
    return created.body;
  }

  const events = (run: ReinforceRun) =>
    (run.thread ?? []).filter((e): e is Extract<RunThreadEntry, { kind: 'event' }> => e.kind === 'event').map((e) => [e.event, e.text]);

  /** run_config through the real tool, with the service as host (the operator session maps to `runId`). */
  function runConfigTool(runId: string) {
    const svc = service!;
    const host: RunControlHost = {
      runIdForSession: () => runId,
      ownsRun: () => true,
      status: (id) => svc.status(id),
      control: (id, action, version) => svc.control(id, action, version),
      configure: (id, patch, opts) => svc.configure(id, patch, opts),
      environmentCommand: (id, action, args) => svc.environmentCommand(id, action, args),
      resetBudget: (id, cash) => svc.resetBudget(id, cash),
    };
    const tool = createRunControlTools(host).find((t) => t.name === 'run_config')!;
    return (args: Record<string, unknown>) => tool.execute(args, { sessionId: 'op' } as unknown as ToolContext);
  }

  it('logs the user own base edits (settings, rules, run chat, draft) and keeps other edits out of the log', async () => {
    const run = await createLive();
    expect(run.config.live).toMatchObject({ baseFacts: null, baseLocked: true, mission: null });
    const id = run.id;

    const patched = await api<ReinforceRun>('PATCH', `/reinforce/${id}`, {
      config: { live: { mission: 'Trade only BTC 5-minute rounds.', episodeSeconds: 300, maxEntriesPerEpisode: 1, baseFacts: [fact(), { text: '' }], intervalSeconds: 10 } },
    });
    expect(patched.status).toBe(200);
    expect(patched.body.config.live).toMatchObject({ mission: 'Trade only BTC 5-minute rounds.', episodeSeconds: 300, maxEntriesPerEpisode: 1, baseFacts: [fact()], intervalSeconds: 10 });
    expect(patched.body.live?.baseLog).toEqual([
      { at: expect.any(Number), field: 'mission', by: 'you', summary: 'Mission: (none) → Trade only BTC 5-minute rounds.' },
      { at: expect.any(Number), field: 'episodeSeconds', by: 'you', summary: 'Round length: (none) → 300 s' },
      { at: expect.any(Number), field: 'maxEntriesPerEpisode', by: 'you', summary: 'Entries per round: (none) → 1' },
      { at: expect.any(Number), field: 'baseFacts', by: 'you', summary: 'Base facts: (none) → One betting round lasts 300 s (5 minutes).' },
    ]);

    // not a base field → not logged; switching the lock is not a base change either
    const other = await api<ReinforceRun>('PATCH', `/reinforce/${id}`, { config: { live: { intervalSeconds: 20, baseLocked: false } } });
    expect(other.body.config.live?.baseLocked).toBe(false);
    expect(other.body.live?.baseLog).toHaveLength(4);

    // PATCH /live/rules (the dashboard's rules editor)
    const rules = await api<ReinforceRun>('PATCH', `/reinforce/${id}/live/rules`, {
      rewardRules: [
        { id: 'profit', sign: '+', description: 'the trade made money' },
        { id: 'loss', sign: '-', description: 'the trade lost money' },
      ],
    });
    expect(rules.status).toBe(200);
    expect(rules.body.live?.baseLog?.at(-1)).toEqual({
      at: expect.any(Number),
      field: 'rewardRules',
      by: 'you',
      summary: 'Reward rules: + the trade made money → + the trade made money; − the trade lost money',
    });

    // APPLY on a change the run chat proposed
    const stored = service!.get(id);
    const reply = appendThreadEntry(stored, {
      kind: 'coordinator',
      text: 'Proposed change',
      replyTo: null,
      configPatch: { live: { mission: 'Trade BTC and ETH rounds.' } } as never,
      patchState: 'proposed',
    });
    const applied = await api<ReinforceRun>('POST', `/reinforce/${id}/messages/${reply.id}/apply`);
    expect(applied.status).toBe(200);
    expect(applied.body.live?.baseLog?.at(-1)).toMatchObject({
      field: 'mission',
      by: 'you (run chat)',
      summary: 'Mission: Trade only BTC 5-minute rounds. → Trade BTC and ETH rounds.',
    });

    // a draft that gets its folder works its rules out itself: "run (draft)"
    const other2 = path.join(tmp, 'project2');
    fs.mkdirSync(other2);
    const draft = await createLive({ rewardRules: [] });
    const moved = await api<ReinforceRun>('PATCH', `/reinforce/${draft.id}`, { config: { workspace: other2 } });
    expect(moved.status).toBe(200);
    expect(moved.body.config.live?.rewardRules.length).toBeGreaterThan(0);
    expect(moved.body.live?.baseLog).toEqual([{ at: expect.any(Number), field: 'rewardRules', by: 'run (draft)', summary: expect.stringMatching(/^Reward rules: \(none\) → /) }]);
  });

  it('turns the operator base changes into proposals while the base is locked, and applies the rest', async () => {
    const run = await createLive({ mission: 'Trade only BTC 5-minute rounds.', episodeSeconds: 300 });
    const id = run.id;
    const runConfig = runConfigTool(id);

    const result = await runConfig({
      patch: { live: { mission: 'Trade BTC 15-minute rounds.', episodeSeconds: '900', intervalSeconds: 10 } },
      reason: 'config.roundSec in the observations is 900.',
    });
    expect(result.isError).toBe(false);
    expect(result.content).toContain('**Applied:**\n- Interval (seconds): 5 → 10');
    expect(result.content).toContain(`${BASE_LOCKED_NOTICE}\n- Mission: Trade only BTC 5-minute rounds. → Trade BTC 15-minute rounds.\n- Round length: 300 s → 900 s`);
    let current = service!.get(id);
    expect(current.config.live).toMatchObject({ mission: 'Trade only BTC 5-minute rounds.', episodeSeconds: 300, intervalSeconds: 10 });
    expect(current.live?.baseLog ?? []).toEqual([]);
    expect(current.live?.baseProposals).toEqual([
      {
        id: expect.stringMatching(/^bp_/),
        at: expect.any(Number),
        by: 'run operator',
        field: 'mission',
        summary: 'Mission: Trade only BTC 5-minute rounds. → Trade BTC 15-minute rounds.',
        reason: 'config.roundSec in the observations is 900.',
        proposed: 'Trade BTC 15-minute rounds.',
        status: 'pending',
        decidedAt: null,
      },
      expect.objectContaining({ by: 'run operator', field: 'episodeSeconds', proposed: 900, summary: 'Round length: 300 s → 900 s', status: 'pending' }),
    ]);
    expect(events(current).filter(([e]) => e === 'phase')).toEqual([
      ['phase', 'Proposed base change (run operator): Mission: Trade only BTC 5-minute rounds. → Trade BTC 15-minute rounds.'],
      ['phase', 'Proposed base change (run operator): Round length: 300 s → 900 s'],
    ]);

    // the same request again: no second proposal, no second event; the default reason
    const again = await runConfig({ patch: { live: { episodeSeconds: 900 } } });
    expect(again.isError).toBe(false);
    current = service!.get(id);
    expect(current.live?.baseProposals).toHaveLength(2);
    expect(events(current).filter(([e]) => e === 'phase')).toHaveLength(2);

    // reward rules are validated like a settings change; an invalid value is reported, the value in force is not proposed
    const rules = await runConfig({ patch: { live: { rewardRules: [{ sign: '-', description: 'held a position past the round' }], maxEntriesPerEpisode: 0, mission: 'Trade only BTC 5-minute rounds.' } } });
    expect(rules.isError).toBe(false);
    expect(rules.content).toContain('Already in the base (nothing to propose): Mission.');
    expect(rules.content).toMatch(/\*\*Not proposed\*\* \(invalid value\): Entries per round: .*maxEntriesPerEpisode/);
    const ruleProposal = service!.get(id).live!.baseProposals!.at(-1)!;
    expect(ruleProposal).toMatchObject({ field: 'rewardRules', reason: 'The run operator wants this change.', proposed: [{ id: 'r1', sign: '-', description: 'held a position past the round', weight: 1 }] });

    // only the user unlocks the base
    const unlock = await runConfig({ patch: { live: { baseLocked: false } } });
    expect(unlock.isError).toBe(true);
    expect(unlock.content).toMatch(/\*\*Not changed\*\* \(live\.baseLocked\): Only the user can unlock the base/);
    expect(service!.get(id).config.live?.baseLocked).toBe(true);
    const invalidOnly = await runConfig({ patch: { live: { episodeSeconds: 'soon' } } });
    expect(invalidOnly.isError).toBe(true);
  });

  it('applies operator base changes directly (and logs them) when the base is unlocked or empty', async () => {
    const empty = await createLive();
    // no mission and no facts yet: nothing to protect
    const first = await runConfigTool(empty.id)({ patch: { live: { mission: 'Trade only BTC.' } } });
    expect(first.content).toContain('**Applied:**');
    expect(service!.get(empty.id).config.live?.mission).toBe('Trade only BTC.');
    expect(service!.get(empty.id).live?.baseLog).toEqual([{ at: expect.any(Number), field: 'mission', by: 'run operator', summary: 'Mission: (none) → Trade only BTC.' }]);
    // …after which it is locked
    const second = await runConfigTool(empty.id)({ patch: { live: { mission: 'Trade anything.' } } });
    expect(second.content).toContain(BASE_LOCKED_NOTICE);

    const open = await createLive({ mission: 'Trade only BTC.', baseLocked: false });
    const res = await runConfigTool(open.id)({ patch: { live: { episodeSeconds: 900, baseLocked: true } } });
    expect(res.content).not.toContain(BASE_LOCKED_NOTICE);
    const cfg = service!.get(open.id).config.live!;
    expect(cfg).toMatchObject({ episodeSeconds: 900, baseLocked: true });
    expect(service!.get(open.id).live?.baseLog).toEqual([{ at: expect.any(Number), field: 'episodeSeconds', by: 'run operator', summary: 'Round length: (none) → 900 s' }]);
    expect(service!.get(open.id).live?.baseProposals ?? []).toEqual([]);
  });

  it('decides proposals over REST: approve applies + logs, reject marks, 404 / 409 / 400', async () => {
    const run = await createLive({ mission: 'Trade only BTC 5-minute rounds.', episodeSeconds: 300 });
    const id = run.id;
    const runConfig = runConfigTool(id);
    await runConfig({
      patch: {
        live: {
          episodeSeconds: 900,
          maxEntriesPerEpisode: 2,
          mission: '',
          rewardRules: [
            { id: 'profit', sign: '+', description: 'the trade made money', weight: 2 },
            { sign: '-', description: 'the trade lost money' },
          ],
        },
      },
      reason: 'Seen in the data.',
    });
    const proposals = service!.get(id).live!.baseProposals!;
    const byField = (field: string) => proposals.find((p) => p.field === field)!;
    expect(byField('mission')).toMatchObject({ proposed: null, summary: 'Mission: Trade only BTC 5-minute rounds. → (none)' });

    // approve → applied, logged, thread event
    const approved = await api<ReinforceRun>('POST', `/reinforce/${id}/live/base/${byField('episodeSeconds').id}`, { decision: 'approve' });
    expect(approved.status).toBe(200);
    expect(approved.body.config.live?.episodeSeconds).toBe(900);
    expect(approved.body.live?.baseProposals?.find((p) => p.field === 'episodeSeconds')).toMatchObject({ status: 'approved', decidedAt: expect.any(Number) });
    expect(approved.body.live?.baseLog).toEqual([
      { at: expect.any(Number), field: 'episodeSeconds', by: 'approved proposal from run operator', summary: 'Round length: 300 s → 900 s' },
    ]);
    expect(events(approved.body).at(-1)).toEqual(['config_changed', 'Approved base change from run operator: Round length: 300 s → 900 s']);

    // approved reward rules → rules_changed
    const rules = await api<ReinforceRun>('POST', `/reinforce/${id}/live/base/${byField('rewardRules').id}`, { decision: 'approve' });
    expect(rules.status).toBe(200);
    expect(rules.body.config.live?.rewardRules.map((r) => `${r.sign}${r.description}×${r.weight}`)).toEqual(['+the trade made money×2', '-the trade lost money×1']);
    expect(events(rules.body).at(-1)?.[0]).toBe('rules_changed');

    // reject → nothing applied
    const rejected = await api<ReinforceRun>('POST', `/reinforce/${id}/live/base/${byField('maxEntriesPerEpisode').id}`, { decision: 'reject' });
    expect(rejected.status).toBe(200);
    expect(rejected.body.config.live?.maxEntriesPerEpisode).toBeNull();
    expect(rejected.body.live?.baseProposals?.find((p) => p.field === 'maxEntriesPerEpisode')).toMatchObject({ status: 'rejected', decidedAt: expect.any(Number) });
    expect(events(rejected.body).at(-1)).toEqual(['phase', 'Rejected base change from run operator: Entries per round: (none) → 2']);
    expect(rejected.body.live?.baseLog).toHaveLength(2);

    // already decided → 409; unknown → 404; a suggestion in words → 400 (it can still be rejected); bad decision → 400
    expect((await api('POST', `/reinforce/${id}/live/base/${byField('episodeSeconds').id}`, { decision: 'reject' })).status).toBe(409);
    expect((await api('POST', `/reinforce/${id}/live/base/bp_nope`, { decision: 'approve' })).status).toBe(404);
    expect((await api('POST', `/reinforce/${id}/live/base/bad!id`, { decision: 'approve' })).status).toBe(404);
    const words = await api<{ error: string }>('POST', `/reinforce/${id}/live/base/${byField('mission').id}`, { decision: 'approve' });
    expect(words.status).toBe(400);
    expect(words.body.error).toMatch(/suggestion in words/);
    expect(service!.get(id).config.live?.mission).toBe('Trade only BTC 5-minute rounds.');
    expect((await api('POST', `/reinforce/${id}/live/base/${byField('mission').id}`, { decision: 'maybe' })).status).toBe(400);
    expect((await api('POST', `/reinforce/${id}/live/base/${byField('mission').id}`)).status).toBe(400);
    expect((await api('POST', `/reinforce/${id}/live/base/${byField('mission').id}`, { decision: 'reject' })).status).toBe(200);
    // not a live run → 400; unknown run → 404
    const goal = await api<ReinforceRun>('POST', '/reinforce', { config: { goal: 'Build a page', workspace: ws, checks: [{ kind: 'judge' }] } });
    expect((await api('POST', `/reinforce/${goal.body.id}/live/base/bp_1`, { decision: 'approve' })).status).toBe(400);
    expect((await api('POST', '/reinforce/0123456789abcdef/live/base/bp_1', { decision: 'approve' })).status).toBe(404);
  });

  it('decides through the controller without an engine and keeps everything across a restart', async () => {
    const run = await createLive({ mission: 'Trade only BTC.', baseFacts: [fact()] as LiveConfig['baseFacts'] });
    const id = run.id;
    await runConfigTool(id)({ patch: { live: { baseFacts: [fact(), { text: 'At most one entry per round.', source: 'docs/GUIDE.md' }] } } });
    const pending = service!.get(id).live!.baseProposals![0];
    expect(pending).toMatchObject({ field: 'baseFacts', status: 'pending' });

    // the controller the service uses (no engine is active for a draft)
    const decided = await (service as unknown as { live: { decideBaseProposal(r: string, p: string, d: 'approve' | 'reject'): Promise<BaseProposal> } }).live.decideBaseProposal(
      id,
      pending.id,
      'approve',
    );
    expect(decided).toMatchObject({ id: pending.id, status: 'approved' });
    expect(service!.get(id).config.live?.baseFacts?.map((f) => f.text)).toEqual(['One betting round lasts 300 s (5 minutes).', 'At most one entry per round.']);
    await expect(
      (service as unknown as { live: { decideBaseProposal(r: string, p: string, d: 'approve' | 'reject'): Promise<BaseProposal> } }).live.decideBaseProposal(id, pending.id, 'approve'),
    ).rejects.toMatchObject({ status: 409 });

    // restart: the config and the base state are loaded from disk again
    await closeServer();
    await service!.shutdown();
    service = makeService();
    await listen(service);
    const reloaded = (await api<ReinforceRun>('GET', `/reinforce/${id}`)).body;
    expect(reloaded.config.live).toMatchObject({ baseLocked: true, mission: 'Trade only BTC.' });
    expect(reloaded.config.live?.baseFacts).toHaveLength(2);
    expect(reloaded.live?.baseProposals).toEqual([expect.objectContaining({ id: pending.id, status: 'approved', field: 'baseFacts' })]);
    expect(reloaded.live?.baseLog).toEqual([
      { at: expect.any(Number), field: 'baseFacts', by: 'approved proposal from run operator', summary: expect.stringMatching(/^Base facts: One betting round/) },
    ]);
  });
});
