import { describe, expect, it } from 'vitest';
import type { BaseFact, LiveConfig, ReinforceRun } from '../../src/shared/reinforce';
import type { OllamaChatRequest, OllamaClient } from '../../src/server/ollama/types';
import {
  BaseProposalError,
  baseChangesBetween,
  contradictedFacts,
  decideBaseProposal,
  isBaseLocked,
  logBaseChanges,
  pathsWithValue,
  proposeBaseChange,
  valueAtPath,
} from '../../src/server/reinforce/live/base';
import { checkFacts, deriveMission, factsExcerpt } from '../../src/server/reinforce/live/mission';

/** SPEC-PHASE3.md §19: base facts that are looked up and checked, a locked base, proposals and the change log. */

const SAMPLE = {
  now: 1790577474612,
  config: { startCash: 1000, fillDelayMs: 2000, roundSec: 300 },
  market: { start: 1790577300, end: 1790577600, minSize: 5 },
  tick: { round: { elapsed: 173.1, remaining: 126.9 }, btc: { twapPct: -0.0132 } },
  rounds: [{ start: 1790577000, outcome: 'Up' }],
};
const DOCS = {
  docs: [{ file: 'docs/PAPER_DESK_GUIDE.md', excerpt: 'A round lasts 5 minutes. Orders fill after a 2-second delay; the minimum is 5 shares. Ties go Up.' }],
  endpoints: [],
  fields: [],
  sources: ['docs/PAPER_DESK_GUIDE.md'],
};

function liveCfg(over: Partial<LiveConfig> = {}): LiveConfig {
  return {
    objective: 'trade the rounds',
    feed: { kind: 'agent_built', description: 'desk' },
    intervalSeconds: 1,
    rewardRules: [
      { id: 'win', sign: '+', description: 'the bet won', weight: 1 },
      { id: 'loss', sign: '-', description: 'the bet lost', weight: 1 },
    ],
    rewardMode: 'code',
    rewardDelaySteps: 1,
    actionMode: 'live',
    policyKind: 'auto',
    policyModel: null,
    runtime: 'python',
    learnEveryObservations: null,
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

function runWith(cfg: LiveConfig): ReinforceRun {
  return { id: 'r1', config: { kind: 'live', live: cfg }, live: { versions: [], championVersion: null } } as unknown as ReinforceRun;
}

describe('base facts are looked up and checked (§19.1)', () => {
  it('confirms a fact by the numbers in the cited document or by the cited observation field, and finds the round length in the data', () => {
    const facts = checkFacts(
      [
        { text: 'Orders fill after a 2-second delay and need at least 5 shares.', source: 'docs/PAPER_DESK_GUIDE.md §4' },
        { text: 'The paper account starts with 1000 USD.', source: 'observation config.startCash' },
        { text: 'Fees are 7% per trade.', source: 'PAPER_DESK_GUIDE.md' },
        { text: 'Rounds settle on Chainlink.', source: 'the model' },
      ],
      DOCS,
      [SAMPLE],
      300,
    );
    expect(facts.map((f) => [f.text.slice(0, 22), f.verified])).toEqual([
      ['One round lasts 300 s ', true],
      ['Orders fill after a 2-', true],
      ['The paper account star', true],
      ['Fees are 7% per trade.', false],
      ['Rounds settle on Chain', false],
    ]);
    expect(facts[0]).toMatchObject({ text: 'One round lasts 300 s (5 minutes).', source: 'observation: config.roundSec = 300', evidencePath: 'config.roundSec', evidenceValue: 300 });
    expect(facts[2]).toMatchObject({ evidencePath: 'config.startCash', evidenceValue: 1000 });
    expect(new Set(facts.map((f) => f.id)).size).toBe(facts.length);
  });

  it('marks a model fact about the round length as confirmed instead of adding a second one', () => {
    const facts = checkFacts([{ text: 'Each betting round lasts 5 minutes.', source: 'docs/PAPER_DESK_GUIDE.md' }], DOCS, [SAMPLE], 300);
    expect(facts).toHaveLength(1);
    expect(facts[0]).toMatchObject({ verified: true, evidencePath: 'config.roundSec', evidenceValue: 300 });
    expect(facts[0].source).toBe('docs/PAPER_DESK_GUIDE.md; observation: config.roundSec = 300');
  });

  it('picks the paragraphs of a document that state how the environment works', () => {
    const doc = '# Paper desk\n\nWelcome!\n\n## Rules\nA round lasts 300 seconds and settles on the TWAP.\n\n## Colours\nThe dashboard is dark.';
    expect(factsExcerpt(doc)).toBe('## Rules\nA round lasts 300 seconds and settles on the TWAP.');
  });

  it('asks the model for facts with sources and returns them checked', async () => {
    const requests: OllamaChatRequest[] = [];
    const ollama = {
      chat: async (req: OllamaChatRequest) => {
        requests.push(req);
        return {
          content: JSON.stringify({
            mission: 'Each 5-minute round you may open at most ONE position — or skip the round. Wait for the moment.',
            episodeSeconds: 300,
            maxEntriesPerEpisode: 1,
            presets: [],
            facts: [{ text: 'Orders fill after a 2-second delay.', source: 'docs/PAPER_DESK_GUIDE.md' }],
          }),
          thinking: '',
          toolCalls: [],
          doneReason: 'stop',
          promptEvalCount: 1,
          evalCount: 1,
          evalDurationNs: 1,
        };
      },
    } as unknown as OllamaClient;
    const draft = await deriveMission({ objective: 'trade', userText: '', workspace: '', feedSamples: [SAMPLE], ollama, model: 'judge', context: DOCS });
    expect(draft.facts.map((f) => [f.text, f.verified])).toEqual([
      ['One round lasts 300 s (5 minutes).', true],
      ['Orders fill after a 2-second delay.', true],
    ]);
    expect(String(requests[0].messages[0].content)).toContain('"facts": 3–8 facts about HOW THE ENVIRONMENT WORKS');
  });
});

describe('a locked base: proposals and the change log (§19.2)', () => {
  it('is locked once there is a mission or facts, unless the user unlocked it', () => {
    expect(isBaseLocked(liveCfg())).toBe(false);
    expect(isBaseLocked(liveCfg({ mission: 'one entry per round' }))).toBe(true);
    expect(isBaseLocked(liveCfg({ baseFacts: [{ id: 'a', text: 'x', source: 'you', verified: false }] }))).toBe(true);
    expect(isBaseLocked(liveCfg({ mission: 'm', baseLocked: false }))).toBe(false);
  });

  it('records a proposal once, never re-proposes what the user rejected, and ignores values already in force', () => {
    const run = runWith(liveCfg({ mission: 'm', episodeSeconds: 300 }));
    const p = proposeBaseChange(run, { by: 'data check', field: 'episodeSeconds', proposed: 900, summary: 'Round length: 300 s → 900 s', reason: 'the data' }, 1)!;
    expect(p).toMatchObject({ status: 'pending', by: 'data check', field: 'episodeSeconds', proposed: 900 });
    expect(proposeBaseChange(run, { by: 'data check', field: 'episodeSeconds', proposed: 900, summary: 'again', reason: '' }, 2)).toBe(p);
    expect(run.live!.baseProposals).toHaveLength(1);
    expect(proposeBaseChange(run, { by: 'x', field: 'episodeSeconds', proposed: 300, summary: 'same', reason: '' }, 3)).toBeNull();
    decideBaseProposal(run, p.id, 'reject', 4);
    expect(p).toMatchObject({ status: 'rejected', decidedAt: 4 });
    expect(run.config.live!.episodeSeconds).toBe(300);
    expect(proposeBaseChange(run, { by: 'data check', field: 'episodeSeconds', proposed: 900, summary: 'Round length: 300 s → 900 s', reason: '' }, 5)).toBeNull();
    expect(run.live!.baseLog ?? []).toEqual([]);
  });

  it('applies an approved proposal and logs it; words cannot be applied', () => {
    const run = runWith(liveCfg({ mission: 'm' }));
    const rules = [
      { id: 'edge', sign: '+', description: 'the entry price was below the win rate', weight: 2 },
      { id: 'loss', sign: '-', description: 'the bet lost', weight: 1 },
    ];
    const p = proposeBaseChange(run, { by: 'reward audit', field: 'rewardRules', proposed: rules, summary: 'Reward rules: …', reason: 'degenerate' }, 1)!;
    decideBaseProposal(run, p.id, 'approve', 2);
    expect(run.config.live!.rewardRules).toEqual(rules);
    expect(run.live!.baseLog).toEqual([
      { at: 2, field: 'rewardRules', by: 'approved proposal from reward audit', summary: 'Reward rules: + the bet won; − the bet lost → + the entry price was below the win rate; − the bet lost' },
    ]);
    const words = proposeBaseChange(run, { by: 'builder v3', field: 'mission', proposed: null, summary: 'Allow a second entry after a reversal', reason: 'NOTES.md' }, 3)!;
    expect(() => decideBaseProposal(run, words.id, 'approve', 4)).toThrow(BaseProposalError);
    expect(() => decideBaseProposal(run, 'nope', 'reject', 4)).toThrow(/not found/);
    expect(() => decideBaseProposal(run, p.id, 'reject', 4)).toThrow(/already approved/);
  });

  it('describes changes between two configs for the log', () => {
    const before = liveCfg({ mission: 'old', episodeSeconds: 300 });
    const after = liveCfg({ mission: 'new', episodeSeconds: 900 });
    const run = runWith(after);
    logBaseChanges(run, baseChangesBetween(before, after, 'you'), 7);
    expect(run.live!.baseLog).toEqual([
      { at: 7, field: 'mission', by: 'you', summary: 'Mission: old → new' },
      { at: 7, field: 'episodeSeconds', by: 'you', summary: 'Round length: 300 s → 900 s' },
    ]);
  });
});

describe('the data check (§19.3)', () => {
  it('finds where a value sits in an observation and notices when the data contradicts a fact', () => {
    expect(pathsWithValue(SAMPLE, 300)).toEqual([{ path: 'config.roundSec', value: 300 }]);
    expect(pathsWithValue({ roundMs: 300000 }, 300)).toEqual([{ path: 'roundMs', value: 300000 }]);
    expect(valueAtPath(SAMPLE, 'rounds.0.outcome')).toBe('Up');
    const facts: BaseFact[] = [
      { id: 'round', text: 'One round lasts 300 s.', source: 'observation', verified: true, evidencePath: 'config.roundSec', evidenceValue: 300 },
      { id: 'cash', text: 'Start cash 1000.', source: 'observation', verified: true, evidencePath: 'config.startCash', evidenceValue: 1000 },
      { id: 'words', text: 'No evidence.', source: 'the model', verified: false },
    ];
    expect(contradictedFacts(facts, SAMPLE)).toEqual([]);
    const changed = { ...SAMPLE, config: { ...SAMPLE.config, roundSec: 900 } };
    expect(contradictedFacts(facts, changed)).toEqual([{ fact: facts[0], now: 900 }]);
    // a field missing in this observation is not a contradiction
    expect(contradictedFacts(facts, { tick: {} })).toEqual([]);
  });
});
