import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type { ReinforceRun } from '../../src/shared/protocol';
import type { BaseFact, BaseProposal, LiveConfig, LiveRunState } from '../../src/shared/reinforce';

/** §19 Base card + base facts editor (static render) and the live store's decideBaseProposal action. */

const liveApiMock = vi.hoisted(() => ({ decideBaseProposal: vi.fn() }));
const toastMock = vi.hoisted(() => vi.fn());

vi.mock('../../src/web/api/ws', () => ({
  socket: { connect: vi.fn(), send: vi.fn(), onEvent: vi.fn(() => () => {}), onStatus: vi.fn(() => () => {}), isConnected: vi.fn(() => true) },
}));
vi.mock('../../src/web/api/reinforceLiveApi', async (importOriginal) => ({
  ...(await importOriginal<typeof import('../../src/web/api/reinforceLiveApi')>()),
  reinforceLiveApi: liveApiMock,
}));
vi.mock('../../src/web/state/store', () => ({ useApp: { getState: () => ({ addToast: toastMock }) } }));
vi.mock('../../src/web/state/reinforceStore', async () => {
  const { create } = await import('zustand');
  const useReinforce = create<{ runs: Record<string, ReinforceRun>; init: () => Promise<void>; loadRun: () => Promise<null> }>()(() => ({
    runs: {},
    init: async () => {},
    loadRun: async () => null,
  }));
  return {
    useReinforce,
    applyRun: (run: ReinforceRun) => useReinforce.setState((s) => ({ runs: { ...s.runs, [run.id]: run } })),
  };
});

import { BaseCard } from '../../src/web/components/reinforce/live/BaseCard';
import { BaseFactsEditor } from '../../src/web/components/reinforce/live/BaseFactsEditor';
import { resetLiveStoreForTests, useLive } from '../../src/web/state/liveStore';
import { useReinforce } from '../../src/web/state/reinforceStore';

const FACTS: BaseFact[] = [
  { id: 'round_length', text: 'One betting round lasts 300 s (5 minutes).', source: 'docs/PAPER_DESK_GUIDE.md', verified: true, evidencePath: 'config.roundSec', evidenceValue: 300 },
  { id: 'fact_2', text: 'Orders settle at the end of the round.', source: 'you', verified: false },
];

const proposal = (over: Partial<BaseProposal> = {}): BaseProposal => ({
  id: 'bp_1',
  at: 1000,
  by: 'reward audit',
  field: 'rewardRules',
  summary: 'Reward rules: + the trade made money → + the round was won; − the round was lost',
  reason: 'The reward read the outcome from the action.',
  proposed: [
    { id: 'won', sign: '+', description: 'the round was won', weight: 1 },
    { id: 'lost', sign: '-', description: 'the round was lost', weight: 1 },
  ],
  status: 'pending',
  decidedAt: null,
  ...over,
});

function liveRun(cfg: Partial<LiveConfig>, live: Partial<LiveRunState>): ReinforceRun {
  return {
    id: 'r1',
    title: 'Desk',
    createdAt: 1,
    updatedAt: 2,
    status: 'running',
    phase: 'live',
    phaseDetail: null,
    branch: null,
    iterations: [],
    bestIteration: null,
    bestScore: null,
    learnings: [],
    stopReason: null,
    config: {
      kind: 'live',
      goal: 'g',
      workspace: 'C:\\w',
      successCriteria: '',
      checks: [],
      appStartCommand: null,
      appUrl: null,
      appReadyPattern: null,
      builderModel: 'm',
      judgeModel: null,
      effort: 'medium',
      contextWindow: 32768,
      maxIterations: 100,
      maxMinutes: null,
      targetScore: 90,
      patience: 3,
      stepsPerIteration: 40,
      yolo: true,
      keepBest: true,
      live: {
        objective: 'o',
        feed: { kind: 'poll_command', command: 'python feed.py' },
        intervalSeconds: 5,
        rewardRules: [],
        rewardMode: 'code',
        rewardDelaySteps: 1,
        actionMode: 'shadow',
        policyKind: 'auto',
        policyModel: null,
        runtime: 'python',
        learnEveryObservations: 200,
        learnEveryMinutes: 30,
        evaluationWindow: 500,
        promoteMarginPct: 5,
        shadowChallenger: true,
        shadowObservations: 50,
        maxPolicyVersions: null,
        decisionTimeoutSeconds: 5,
        ...cfg,
      },
    },
    live: {
      championVersion: null,
      challengerVersion: null,
      versions: [],
      metrics: { steps: 0, totalReward: 0, meanReward: null, rollingReward: null, positiveRate: null, lastObservationAt: null, feedStatus: 'running', feedError: null },
      recentSteps: [],
      rewardSeries: [],
      rewardFunctionPath: null,
      rewardFunctionApproved: false,
      lastLearnAt: null,
      nextLearnAt: null,
      learning: false,
      ...live,
    },
  } as ReinforceRun;
}

beforeEach(() => {
  resetLiveStoreForTests();
  liveApiMock.decideBaseProposal.mockReset();
  toastMock.mockReset();
});

afterEach(() => {
  vi.clearAllMocks();
});

describe('Base card', () => {
  it('shows the mission, limits, facts, pending proposals with APPROVE / REJECT and the change-log toggle', () => {
    const run = liveRun(
      { mission: 'Each round at most ONE position.', episodeSeconds: 300, maxEntriesPerEpisode: 1, baseFacts: FACTS },
      {
        baseProposals: [
          proposal(),
          proposal({ id: 'bp_2', at: 2000, by: 'data check', field: 'mission', summary: 'Mission: … → (none)', proposed: null }),
          proposal({ id: 'bp_3', status: 'rejected', decidedAt: 3000 }),
        ],
        baseLog: [{ at: 500, field: 'mission', by: 'you', summary: 'Mission: (none) → Each round at most ONE position.' }],
      },
    );
    const html = renderToStaticMarkup(createElement(BaseCard, { run, cfg: run.config.live!, now: 5000 }));
    expect(html).toContain('aria-label="Base"');
    expect(html).toContain('Each round at most ONE position.');
    expect(html).toContain('Round 300 s (5 min) · at most 1 entry per round');
    expect(html).toContain('One betting round lasts 300 s (5 minutes).');
    expect(html).toContain('docs/PAPER_DESK_GUIDE.md');
    expect(html).toMatch(/lc-rl-fact-mark is-ok[^>]*><span aria-hidden="true">✓<\/span>confirmed/);
    expect(html).toMatch(/lc-rl-fact-mark is-unsure[^>]*><span aria-hidden="true">\?<\/span>unconfirmed/);
    // 2 pending (badge), newest first; the rejected one only in the collapsed change log
    expect(html).toMatch(/class="lc-rl-base-count"[^>]*>2</);
    expect(html.indexOf('data check')).toBeLessThan(html.indexOf('reward audit'));
    expect(html).toContain('The reward read the outcome from the action.');
    expect(html).toContain('the round was won');
    expect(html).toContain('<span class="lc-rl-rv-sign" aria-label="Penalty">−</span>');
    // the suggestion in words: APPROVE disabled, tooltip on the wrapper
    expect(html).toContain('title="A suggestion in words — edit the base in SETTINGS"');
    expect((html.match(/>Approve</g) ?? []).length).toBe(2);
    expect(html).toMatch(/<button type="button" class="lc-btn lc-btn-primary lc-btn-mono lc-rl-btn-sm" disabled=""/);
    expect(html).toContain('Change log');
    expect(html).not.toContain('Decided proposals');
    expect(html).toContain('Locked');
  });

  it('shows an unlocked base without proposals', () => {
    const run = liveRun({ mission: null, episodeSeconds: 60, baseLocked: false }, {});
    const html = renderToStaticMarkup(createElement(BaseCard, { run, cfg: run.config.live!, now: 5000 }));
    expect(html).toContain('No mission yet');
    expect(html).toContain('Unlocked');
    expect(html).not.toContain('Proposed changes');
    expect(html).not.toContain('lc-rl-base-count');
  });
});

describe('base facts editor', () => {
  it('renders one editable row per fact with its source, mark and remove button, and ADD FACT', () => {
    const html = renderToStaticMarkup(createElement(BaseFactsEditor, { facts: FACTS, onChange: () => {} }));
    expect((html.match(/class="lc-input lc-rl-fact-input"/g) ?? []).length).toBe(2);
    expect(html).toContain('value="One betting round lasts 300 s (5 minutes)."');
    expect(html).toContain('aria-label="Remove base fact 2"');
    expect(html).toContain('Add fact');
    expect(html).toContain('2 / 20');
    expect(renderToStaticMarkup(createElement(BaseFactsEditor, { facts: [], onChange: () => {} }))).toContain('No base facts yet');
  });
});

describe('liveStore.decideBaseProposal', () => {
  it('posts the decision, applies the returned run and toasts', async () => {
    const run = liveRun({}, { baseProposals: [proposal({ status: 'approved', decidedAt: 9 })] });
    liveApiMock.decideBaseProposal.mockResolvedValue(run);
    await expect(useLive.getState().decideBaseProposal('r1', 'bp_1', 'approve')).resolves.toBe(true);
    expect(liveApiMock.decideBaseProposal).toHaveBeenCalledWith('r1', 'bp_1', 'approve');
    expect(useReinforce.getState().runs.r1).toBe(run);
    expect(toastMock).toHaveBeenCalledWith('success', 'Base change approved — it applies from now on.');
    expect(useLive.getState().busy.r1).toBeUndefined();
  });

  it('reports a failed decision', async () => {
    liveApiMock.decideBaseProposal.mockRejectedValue(new Error('This proposal was already approved.'));
    await expect(useLive.getState().decideBaseProposal('r1', 'bp_1', 'reject')).resolves.toBe(false);
    expect(toastMock).toHaveBeenCalledWith('error', "Couldn't reject the base change: This proposal was already approved.");
    expect(useLive.getState().busy.r1).toBeUndefined();
  });
});
