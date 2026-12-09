import { describe, expect, it } from 'vitest';
import type { LiveConfig } from '../../src/shared/reinforce';
import type { OllamaChatRequest, OllamaClient } from '../../src/server/ollama/types';
import { outcomeReadsFromAction } from '../../src/server/reinforce/live/engine';
import { buildMissionPrompt, defaultMission, deriveMission, liveOrderCap, missionLimitsLine } from '../../src/server/reinforce/live/mission';
import { isTradingConfig, missionSection } from '../../src/server/reinforce/live/prompts';

/** SPEC-PHASE3.md §18: the mission, its limits, the live order cap and rewards that read outcomes from the action. */

const EMPTY_CONTEXT = { docs: [], endpoints: [], fields: [], sources: [] };

function fakeOllama(reply: unknown, requests: OllamaChatRequest[] = []): OllamaClient {
  return {
    baseUrl: 'http://fake',
    chat: async (req: OllamaChatRequest) => {
      requests.push(req);
      return { content: typeof reply === 'string' ? reply : JSON.stringify(reply), thinking: '', toolCalls: [], doneReason: 'stop', promptEvalCount: 1, evalCount: 1, evalDurationNs: 1 };
    },
  } as unknown as OllamaClient;
}

function cfg(over: Partial<LiveConfig> = {}): LiveConfig {
  return {
    objective: 'maximize net profit on Polymarket 5-minute Bitcoin Up/Down markets',
    feed: { kind: 'agent_built', description: 'the paper desk' },
    intervalSeconds: 1,
    rewardRules: [],
    rewardMode: 'code',
    rewardDelaySteps: 1,
    actionMode: 'live',
    policyKind: 'auto',
    policyModel: null,
    runtime: 'python',
    learnEveryObservations: 200,
    learnEveryMinutes: null,
    evaluationWindow: 500,
    promoteMarginPct: 5,
    shadowChallenger: false,
    shadowObservations: 36,
    maxPolicyVersions: null,
    decisionTimeoutSeconds: 5,
    ...over,
  } as LiveConfig;
}

describe('mission drafting (§18.2)', () => {
  it('asks the judge model for the mission, the round length and the entry limit, and keeps what it answers', async () => {
    const requests: OllamaChatRequest[] = [];
    const draft = await deriveMission({
      objective: 'maximize net profit on 5-minute Bitcoin Up/Down rounds',
      userText: 'buy Up or Down once per round',
      workspace: '',
      feedSamples: [{ tick: { btc: { twapPct: 0.02 }, round: { elapsed: 12 } } }],
      ollama: fakeOllama(
        {
          mission: 'Each 5-minute round (300 s) you may open at most ONE position: buy Up or buy Down — or skip the round.\nWatch the round and enter only when the TWAP edge clears your threshold.',
          episodeSeconds: 300,
          maxEntriesPerEpisode: 1,
          presets: ['early_trend: from 60 s on, TWAP ≥ 0.05% away from the start', 'late_value: last 60 s, price below 80¢'],
        },
        requests,
      ),
      model: 'judge:latest',
      context: EMPTY_CONTEXT,
      environmentNotes: 'The state has `tick.btc.twapPct` and `tick.round.elapsed`.',
    });
    expect(draft).toMatchObject({ episodeSeconds: 300, maxEntriesPerEpisode: 1, model: 'judge:latest', problem: null });
    expect(draft.mission).toMatch(/^Each 5-minute round \(300 s\) you may open at most ONE position/);
    expect(draft.presets).toHaveLength(2);
    expect(requests).toHaveLength(1);
    const system = String(requests[0].messages[0].content);
    expect(system).toContain('You write the MISSION of a live reinforcement-learning run');
    expect(system).toContain('vision-capable model');
    expect(system).toContain('change one thing at a time');
    const user = String(requests[0].messages[1].content);
    expect(user).toContain('# Environment notes (ENVIRONMENT.md)');
    expect(user).toContain('tick.btc.twapPct');
  });

  it('falls back to the default mission when no model answers usable JSON', async () => {
    const draft = await deriveMission({
      objective: 'trade the sine wave',
      userText: '',
      workspace: '',
      ollama: fakeOllama({ learnings: [] }),
      model: 'judge:latest',
      context: EMPTY_CONTEXT,
    });
    expect(draft).toMatchObject({ model: null, episodeSeconds: null, maxEntriesPerEpisode: null });
    expect(draft.problem).toMatch(/the model did not answer usable JSON/);
    expect(draft.mission).toBe(defaultMission('trade the sine wave'));
    expect(draft.mission).toContain('waiting and skipping are normal');
    expect(await deriveMission({ objective: 'x', userText: '', workspace: '', ollama: null, model: '', context: EMPTY_CONTEXT })).toMatchObject({
      problem: 'no judge model is selected',
    });
  });

  it('builds the prompt from the objective, the user, the docs and the samples', () => {
    const p = buildMissionPrompt({
      objective: 'maximize profit',
      userText: 'only one bet per round please',
      context: { docs: [{ file: 'docs/GUIDE.md', excerpt: 'Episode: one 5-minute round' }], endpoints: ['POST /api/buy'], fields: [], sources: [] },
      feedSamples: [{ a: 1 }],
    });
    expect(p.user).toContain('# Objective\nmaximize profit');
    expect(p.user).toContain('# docs/GUIDE.md (excerpt — cite this file name as a source)\nEpisode: one 5-minute round');
    expect(p.user).toContain('# API endpoints found\nPOST /api/buy');
    expect(p.user).toContain('# Sample observations');
  });
});

describe('mission limits, prompt section and order cap (§18.2–18.3)', () => {
  it('describes the limits and derives the live order cap only with both numbers', () => {
    expect(missionLimitsLine(cfg({ episodeSeconds: 300, maxEntriesPerEpisode: 1 }))).toBe('one round / episode lasts 300 s · at most 1 entry (new positions) per round');
    expect(missionLimitsLine(cfg())).toBe('');
    expect(liveOrderCap(cfg({ episodeSeconds: 300, maxEntriesPerEpisode: 1 }))).toEqual({ cap: 3, windowSeconds: 300 });
    expect(liveOrderCap(cfg({ episodeSeconds: 300, maxEntriesPerEpisode: 2 }))).toEqual({ cap: 6, windowSeconds: 300 });
    expect(liveOrderCap(cfg({ episodeSeconds: 300 }))).toBeNull();
  });

  it('puts the mission first in builder prompts, with its limits', () => {
    expect(missionSection(cfg())).toBe('');
    const section = missionSection(cfg({ mission: 'Each round at most ONE position.', episodeSeconds: 300, maxEntriesPerEpisode: 1 }));
    expect(section).toMatch(
      /^# Mission — always follow it \(it overrides your own ideas\)\nEach round at most ONE position\.\nLimits: one round \/ episode lasts 300 s · at most 1 entry \(new positions\) per round\.\n\n# The base is fixed\n/,
    );
    expect(section).toContain('add ONE line `Base change proposal: <what should change and why>` to NOTES.md');
    // unlocked: no "fixed" section; base facts are listed with their confirmation mark and source
    const open = missionSection(
      cfg({
        mission: 'M',
        baseLocked: false,
        baseFacts: [
          { id: 'round', text: 'One round lasts 300 s.', source: 'observation: config.roundSec = 300', verified: true },
          { id: 'fee', text: 'No fees.', source: 'docs/GUIDE.md', verified: false },
        ],
      }),
    );
    expect(open).not.toContain('# The base is fixed');
    expect(open).toContain(
      '# Base facts — how the environment works (looked up by the run; ✓ confirmed in the docs or the data, ? not confirmed)\n- ✓ One round lasts 300 s. (observation: config.roundSec = 300)\n- ? No fees. (docs/GUIDE.md)',
    );
  });

  it('treats a run as trading when the objective, the rules or the mission speak of trades', () => {
    expect(isTradingConfig(cfg())).toBe(false);
    expect(isTradingConfig(cfg({ objective: 'predict the next move', mission: 'buy Up or Down once per round' }))).toBe(true);
    expect(isTradingConfig(cfg({ objective: 'trade the wave' }))).toBe(true);
    // §20: the default mission is for any kind of run — it never makes a non-trading run look like trading
    expect(isTradingConfig(cfg({ objective: 'keep the room at 21 degrees', mission: defaultMission('keep the room at 21 degrees') }))).toBe(false);
    expect(defaultMission('x')).not.toMatch(/\b(?:buy|sell|order|bet|position|trade)/i);
  });
});

describe('rewards that read outcomes from the action (§18.4)', () => {
  it('finds outcome fields read from the action that no action carries', () => {
    const py = 'def reward(history, t):\n    action = history[t].get("action", {})\n    pnl = action.get("pnl")\n    side = action.get("side")\n    x = action["realized_pnl"]\n';
    expect(outcomeReadsFromAction(py, [])).toEqual(['pnl', 'realized_pnl']);
    expect(outcomeReadsFromAction(py, [{ pnl: 1 }])).toEqual(['realized_pnl']);
    const js = 'export function reward(history, t) { const a = history[t].action; return { breakdown: { win: step.action?.profit > 0 ? 1 : 0, up: action.side === "Up" ? 1 : 0 } }; }';
    expect(outcomeReadsFromAction(js, [])).toEqual(['profit']);
    // what the policy decides (side, price, traded, the API response) is fine to read
    expect(outcomeReadsFromAction('action.get("traded"); action.get("result"); action["response"]; action.win_prob', [])).toEqual([]);
  });
});
