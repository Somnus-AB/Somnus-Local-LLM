/** Builders for Reinforce web tests (goal and LIVE runs). Not a test file itself. */
import type { ReinforceConfig, ReinforceIteration, ReinforceRun } from '../../src/shared/protocol';
import type { LiveConfig, LiveMetrics, LivePolicyVersion, LiveRunState, LiveStep } from '../../src/shared/reinforce';

export function config(patch: Partial<ReinforceConfig> = {}): ReinforceConfig {
  return {
    goal: 'Build a todo app',
    workspace: 'C:\\work\\todo',
    successCriteria: '',
    checks: [{ id: 'chk_1', kind: 'judge', label: 'Meets the goal', weight: 1, rubric: 'ok' }],
    appStartCommand: null,
    appUrl: null,
    appReadyPattern: null,
    builderModel: 'qwen3.6:latest',
    judgeModel: null,
    effort: 'medium',
    contextWindow: 32768,
    maxIterations: 8,
    maxMinutes: null,
    targetScore: 90,
    patience: 3,
    stepsPerIteration: 40,
    yolo: true,
    keepBest: true,
    ...patch,
  };
}

export function iteration(index: number, patch: Partial<ReinforceIteration> = {}): ReinforceIteration {
  return {
    index,
    startedAt: 1000 + index,
    endedAt: 2000 + index,
    phase: 'done',
    plan: '',
    sessionId: null,
    builderReport: '',
    score: null,
    delta: null,
    kept: null,
    commit: null,
    learnings: [],
    screenshots: [],
    error: null,
    ...patch,
  };
}

export function goalRun(patch: Partial<ReinforceRun> = {}): ReinforceRun {
  return {
    id: 'run_goal',
    title: 'Todo',
    createdAt: 1,
    updatedAt: 10,
    config: config(),
    status: 'running',
    phase: 'building',
    phaseDetail: null,
    branch: 'reinforce/run_goal',
    iterations: [iteration(0), iteration(1), iteration(2, { endedAt: null })],
    bestIteration: 1,
    bestScore: 72.5,
    learnings: [],
    stopReason: null,
    ...patch,
  };
}

export function metrics(patch: Partial<LiveMetrics> = {}): LiveMetrics {
  return {
    steps: 0,
    totalReward: 0,
    meanReward: null,
    rollingReward: null,
    positiveRate: null,
    lastObservationAt: null,
    feedStatus: 'running',
    feedError: null,
    ...patch,
  };
}

export function version(n: number, status: LivePolicyVersion['status']): LivePolicyVersion {
  return {
    version: n,
    createdAt: n,
    status,
    path: `.localclaude/live/policies/v${n}`,
    sessionId: null,
    commit: null,
    approach: 'heuristic',
    summary: '',
    replayReward: null,
    baselineReplayReward: null,
    shadowReward: null,
    shadowSteps: 0,
    liveReward: null,
    liveSteps: 0,
    learnings: [],
    error: null,
  };
}

export function step(seq: number, reward: number | null): LiveStep {
  return {
    seq,
    at: seq * 1000,
    observation: { price: seq },
    action: 'up',
    reward,
    breakdown: [],
    policyVersion: 1,
    shadow: null,
    error: null,
  };
}

export function liveState(patch: Partial<LiveRunState> = {}): LiveRunState {
  return {
    championVersion: 2,
    challengerVersion: null,
    versions: [version(1, 'retired'), version(2, 'champion'), version(3, 'rejected')],
    metrics: metrics({ steps: 40, rollingReward: 0.42 }),
    recentSteps: [step(1, 1), step(2, null)],
    rewardSeries: [],
    rewardFunctionPath: '.localclaude/live/reward.py',
    rewardFunctionApproved: true,
    lastLearnAt: null,
    nextLearnAt: null,
    learning: false,
    ...patch,
  };
}

export function liveConfig(patch: Partial<LiveConfig> = {}): LiveConfig {
  return {
    objective: 'Predict the next move',
    feed: { kind: 'poll_command', command: 'python feed.py' },
    intervalSeconds: 5,
    rewardRules: [{ id: 'r1', sign: '+', description: 'direction right', weight: 1 }],
    rewardMode: 'code',
    rewardDelaySteps: 1,
    actionMode: 'shadow',
    policyKind: 'auto',
    policyModel: null,
    runtime: 'python',
    learnEveryObservations: 200,
    learnEveryMinutes: null,
    evaluationWindow: 500,
    promoteMarginPct: 5,
    shadowChallenger: true,
    shadowObservations: 50,
    maxPolicyVersions: null,
    decisionTimeoutSeconds: 5,
    ...patch,
  };
}

export function liveRun(patch: Partial<ReinforceRun> = {}): ReinforceRun {
  return goalRun({
    id: 'run_live',
    title: 'Predict direction',
    phase: 'live',
    iterations: [],
    bestIteration: null,
    bestScore: null,
    config: config({ kind: 'live', goal: 'Predict the next move', live: liveConfig() }),
    live: liveState(),
    ...patch,
  });
}
