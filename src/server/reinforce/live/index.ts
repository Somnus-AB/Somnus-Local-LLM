import fs from 'node:fs';
import fsp from 'node:fs/promises';
import path from 'node:path';
import type { LiveFeedTestRequest, LiveStep, LiveStepsPage, ReinforceRun, RewardRule } from '../../../shared/reinforce';
import { pathKey, writeFileAtomic } from '../../config';
import { HttpError } from '../../security';
import { RETRY_BACKOFF_MS } from '../autopilot';
import { Git } from '../git';
import { EXPLORATION_TURNS, MIN_REWARDED_STEPS_FOR_LEARNING, liveStartProblem, normalizeRewardRules, sanitizeStoredLiveState } from './config';
import { LiveRunEngine, assertPromotable, promoteInRun, recoverLiveRun } from './engine';
import { testFeed } from './feeds';
import { killAllHarnessProcesses } from './harness';
import { readRunLines } from './jsonl';
import { liveLayout, liveRelPaths } from './paths';
import { baseDecisionEvent, decideBaseProposal } from './base';
import { resetEnvironmentBudget, runEnvironmentUrl } from './budget';
import { eventThreadEntry, policyThreadEntry, reportThreadEntry } from './threadHooks';
import type { LiveController, LiveControllerOptions, LiveDeps, LiveRewardSourceFile, ResolvedLiveOptions } from './types';

/**
 * LIVE reinforcement controller (SPEC-PHASE3.md §9.1). S-reinforce creates it with {@link LiveDeps} and delegates
 * every `kind: 'live'` run plus the `/api/reinforce/:id/live/*` and `/api/reinforce/live/test-feed` routes to it.
 * Methods throw HttpError (400 / 404 / 409) for client mistakes.
 *
 * Run thread (§10.1): the engine consumes `run.pendingInstructions` at the start of every improvement cycle (marking
 * the matching user entries applied) and reports policy status changes / learnings through `deps.onThreadEvent`.
 *
 * AUTOPILOT (§13, `config.autopilot`): a failed setup / improvement cycle is retried with back-off instead of failing
 * the run (fallback builder model after repeated model failures), a stalled feed is restarted and — for agent-built
 * feeds — repaired by a builder, a failed environment process is started again periodically, and the service resumes
 * such runs after a restart. `recover` itself only pauses; the service decides what to resume.
 */

export type { LiveController, LiveControllerOptions, LiveDeps, LiveRewardSourceFile } from './types';
export { resetEnvironmentBudget, runEnvironmentUrl, type BudgetResetResult } from './budget';
export {
  LIVE_DEFAULTS,
  LIVE_LIMITS,
  MIN_REWARDED_STEPS_FOR_LEARNING,
  defaultLiveConfig,
  initialLiveMetrics,
  initialLiveRunState,
  isLiveRun,
  liveStartProblem,
  normalizeFeedSource,
  normalizeLiveConfig,
  normalizeRewardRules,
  sanitizeStoredLiveConfig,
  sanitizeStoredLiveState,
} from './config';
export { recoverLiveRun } from './engine';
export { testFeed } from './feeds';
export { killAllHarnessProcesses } from './harness';
export { liveLayout, liveRelPaths, resolveHarnessDir } from './paths';
export { markInstructionsApplied, pendingInstructionsOf } from './threadHooks';

const MAX_STEPS_PAGE = 500;

function resolveOptions(options: LiveControllerOptions): ResolvedLiveOptions {
  return {
    git: options.git ?? new Git(),
    minRewardedSteps: options.minRewardedSteps ?? MIN_REWARDED_STEPS_FOR_LEARNING,
    broadcastIntervalMs: options.broadcastIntervalMs ?? 500,
    tickMs: options.tickMs ?? 1000,
    stallFactor: options.stallFactor ?? 3,
    startGraceMs: options.startGraceMs ?? 10_000,
    feedBackoffMinMs: options.feedBackoffMinMs ?? 2000,
    feedBackoffMaxMs: options.feedBackoffMaxMs ?? 60_000,
    setupRepairRounds: options.setupRepairRounds ?? 2,
    replayTimeoutMs: options.replayTimeoutMs ?? 120_000,
    sampleObservations: options.sampleObservations ?? 20,
    sampleTimeoutMs: options.sampleTimeoutMs ?? 20_000,
    environmentRetryMs: options.environmentRetryMs?.length ? options.environmentRetryMs : [2000, 5000, 15_000, 30_000, 60_000],
    deliverableNudges: options.deliverableNudges ?? 2,
    explorationTurns: options.explorationTurns ?? EXPLORATION_TURNS,
    retryBackoffMs: options.retryBackoffMs?.length ? options.retryBackoffMs : [...RETRY_BACKOFF_MS],
    healStallFactor: options.healStallFactor ?? 5,
    healStallMinMs: options.healStallMinMs ?? 60_000,
    healFeedErrorMs: options.healFeedErrorMs ?? 120_000,
    healMaxFeedRestarts: options.healMaxFeedRestarts ?? 3,
    healEnvironmentRetryMs: options.healEnvironmentRetryMs ?? 600_000,
    feedRepairTestMs: options.feedRepairTestMs ?? 20_000,
    healRewardErrors: options.healRewardErrors ?? 20,
    selfHealRepeatMs: options.selfHealRepeatMs ?? 30 * 60_000,
    shadowPatienceFactor: options.shadowPatienceFactor ?? 3,
    runnerStartTimeoutMs: options.runnerStartTimeoutMs ?? 180_000,
    modelCallTimeoutMs: options.modelCallTimeoutMs ?? 10 * 60_000,
    deadPolicyMinDecisions: options.deadPolicyMinDecisions ?? 60,
    deadPolicyMinutes: options.deadPolicyMinutes ?? 15,
    policyRepairMaxFailures: options.policyRepairMaxFailures ?? 3,
    policyRepairPauseMs: options.policyRepairPauseMs ?? 60 * 60_000,
    now: options.now ?? Date.now,
  };
}

function sanitizeStep(raw: unknown): LiveStep | null {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return null;
  const { runId: _runId, ...rest } = raw as Record<string, unknown> & { runId?: unknown };
  const state = sanitizeStoredLiveState({ recentSteps: [rest] });
  return state.recentSteps[0] ?? null;
}

export function createLiveController(deps: LiveDeps, options: LiveControllerOptions = {}): LiveController {
  const opts = resolveOptions(options);
  const engines = new Map<string, LiveRunEngine>();

  const requireRun = (runId: string): ReinforceRun => {
    const run = deps.getRun(runId);
    if (!run) throw new HttpError(404, 'Run not found.');
    if (run.config.kind !== 'live' || !run.config.live) throw new HttpError(400, 'This is not a live run.');
    return run;
  };

  const activeEngine = (runId: string): LiveRunEngine | null => {
    const e = engines.get(runId);
    return e && !e.halted ? e : null;
  };

  const save = (run: ReinforceRun) => {
    run.updatedAt = opts.now();
    deps.saveRun(run);
  };

  /** Environment of a run without an active engine: pause keeps keep-running processes, stop ends all owned ones. */
  const stopEnvironment = async (runId: string, includeKeepRunning: boolean) => {
    const env = deps.environment;
    if (!env) return;
    try {
      env.setActive(runId, false);
      await env.stop(runId, includeKeepRunning ? { includeKeepRunning: true } : {});
    } catch (err) {
      console.error(`[localclaude] live run ${runId}: stopping the environment failed: ${err instanceof Error ? err.message : String(err)}`);
    }
  };

  /** Promote / rollback of a run without an active engine (the next start uses the new champion). */
  const promoteStored = (run: ReinforceRun, version: number, how: 'promote' | 'rollback') => {
    assertPromotable(run, version);
    const previous = promoteInRun(run, version);
    const text = how === 'rollback' ? `Rolled back to v${version}.` : `v${version} was promoted manually.`;
    run.phaseDetail = text;
    save(run);
    if (previous !== version) reportThreadEntry(deps, run.id, policyThreadEntry(version, 'champion', text, opts.now()));
  };

  async function start(runId: string): Promise<void> {
    const run = requireRun(runId);
    if (activeEngine(runId)) return;
    const previous = engines.get(runId);
    if (previous?.halting) await previous.halting;
    const problem = liveStartProblem(run.config);
    if (problem) throw new HttpError(400, problem);
    const workspace = path.resolve(run.config.workspace);
    let isDir = false;
    try {
      isDir = fs.statSync(workspace).isDirectory();
    } catch {
      isDir = false;
    }
    if (!isDir) throw new HttpError(400, `The project folder no longer exists: ${workspace}`);
    for (const e of engines.values()) {
      if (e.runId !== runId && !e.halted && pathKey(e.workspace) === pathKey(workspace)) {
        throw new HttpError(409, 'Another live run is active in this folder. Pause or stop it first.');
      }
    }
    run.live = run.live ? sanitizeStoredLiveState(run.live) : sanitizeStoredLiveState(null);
    const engine = new LiveRunEngine(runId, workspace, deps, opts, (finished) => {
      if (engines.get(finished.runId) === finished) engines.delete(finished.runId);
    });
    engines.set(runId, engine);
    try {
      await engine.begin();
    } catch (err) {
      engines.delete(runId);
      throw err;
    }
  }

  /** New reward rules in run.config: an active engine regenerates what depends on them, else the rules file is updated. */
  async function rulesChanged(run: ReinforceRun): Promise<void> {
    const engine = activeEngine(run.id);
    if (engine) {
      await engine.onRulesChanged();
      return;
    }
    const cfg = run.config.live!;
    const layout = liveLayout(run.config.workspace, cfg.runtime);
    if (!run.config.workspace || !fs.existsSync(layout.root)) return;
    await writeFileAtomic(
      layout.rules,
      `${JSON.stringify(
        {
          objective: cfg.objective,
          rewardMode: cfg.rewardMode,
          rewardDelaySteps: cfg.rewardDelaySteps,
          rewardRules: cfg.rewardRules.map((r) => ({ id: r.id, sign: r.sign, weight: r.weight, description: r.description })),
        },
        null,
        2,
      )}\n`,
    ).catch(() => undefined);
  }

  const controller: LiveController = {
    start,

    async pause(runId) {
      const run = requireRun(runId);
      const engine = activeEngine(runId);
      if (engine) {
        await engine.halt('pause');
        return;
      }
      const halting = engines.get(runId)?.halting;
      if (halting) {
        await halting;
        return;
      }
      if (run.status === 'running') {
        recoverLiveRun(run, opts.now());
        run.phaseDetail = 'Paused.';
        save(run);
        await stopEnvironment(runId, false);
        return;
      }
      if (run.status !== 'paused') throw new HttpError(409, 'Only a running run can be paused.');
    },

    async resume(runId) {
      requireRun(runId);
      if (activeEngine(runId)) return;
      // A completed run (e.g. its policy version budget is used up) keeps acting with the champion; no further
      // improvement cycles start until the budget is raised.
      await start(runId);
    },

    async stop(runId, stopOpts = {}) {
      const run = requireRun(runId);
      const engine = activeEngine(runId);
      if (engine) {
        await engine.halt(stopOpts.force ? 'force' : 'stop');
        return;
      }
      const halting = engines.get(runId)?.halting;
      if (halting) {
        await halting;
        return;
      }
      if (run.status === 'running' || run.status === 'paused' || run.status === 'draft') {
        recoverLiveRun(run, opts.now());
        run.status = 'stopped';
        run.phase = 'done';
        run.phaseDetail = null;
        run.stopReason = stopOpts.force ? 'Force-stopped by the user.' : 'Stopped by the user.';
        save(run);
      }
      await stopEnvironment(runId, true);
    },

    async learnNow(runId) {
      requireRun(runId);
      const engine = activeEngine(runId);
      if (!engine) throw new HttpError(409, 'Start or resume the run first.');
      engine.learnNow();
    },

    async promote(runId, version) {
      const run = requireRun(runId);
      const engine = activeEngine(runId);
      if (engine) {
        await engine.promote(version, 'promote');
        return;
      }
      promoteStored(run, version, 'promote');
    },

    async rollback(runId, version) {
      const run = requireRun(runId);
      const engine = activeEngine(runId);
      if (engine) {
        await engine.promote(version, 'rollback');
        return;
      }
      promoteStored(run, version, 'rollback');
    },

    async approveReward(runId) {
      const run = requireRun(runId);
      const live = run.live;
      const cfg = run.config.live!;
      if (!live || (cfg.rewardMode !== 'judge' && !live.rewardFunctionPath)) {
        throw new HttpError(409, 'There is no generated reward function to approve yet.');
      }
      live.rewardFunctionApproved = true;
      save(run);
      const engine = activeEngine(runId);
      if (engine?.waitingApproval) await engine.approve();
    },

    async updateRules(runId, rules: RewardRule[]) {
      const run = requireRun(runId);
      const normalized = normalizeRewardRules(rules);
      run.config = { ...run.config, live: { ...run.config.live!, rewardRules: normalized } };
      save(run);
      await rulesChanged(run);
    },

    async steps(runId, offset, limit): Promise<LiveStepsPage> {
      const run = requireRun(runId);
      const safeOffset = Number.isFinite(offset) ? Math.max(0, Math.floor(offset)) : 0;
      const safeLimit = Number.isFinite(limit) ? Math.min(MAX_STEPS_PAGE, Math.max(1, Math.floor(limit))) : 100;
      const layout = liveLayout(run.config.workspace, run.config.live!.runtime);
      const page = await readRunLines(layout.steps, runId, safeOffset, safeLimit);
      return {
        offset: safeOffset,
        limit: safeLimit,
        total: page.total,
        steps: page.items.map(sanitizeStep).filter((s): s is LiveStep => s !== null),
      };
    },

    testFeed(req: LiveFeedTestRequest) {
      return testFeed(req, { shell: deps.getSettings().shell });
    },

    recover(run) {
      return recoverLiveRun(run, opts.now());
    },

    async shutdown() {
      await Promise.allSettled([...engines.values()].map((e) => e.halt('shutdown')));
      engines.clear();
      await killAllHarnessProcesses();
    },

    async rewardSource(runId) {
      const run = requireRun(runId);
      const runtime = run.config.live!.runtime;
      const layout = liveLayout(run.config.workspace, runtime);
      const rel = liveRelPaths(runtime);
      const files: LiveRewardSourceFile[] = [];
      for (const [abs, relPath] of [
        [layout.reward, rel.reward],
        [layout.rewardTest, rel.rewardTest],
      ] as const) {
        try {
          const content = await fsp.readFile(abs, 'utf8');
          files.push({ path: relPath, content: content.length > 200_000 ? `${content.slice(0, 200_000)}\n…` : content });
        } catch {
          /* not written yet */
        }
      }
      if (!files.length) throw new HttpError(404, 'The reward function has not been written yet.');
      return { files };
    },

    isActive(runId) {
      return activeEngine(runId) !== null;
    },

    async resetBudget(runId) {
      const run = requireRun(runId);
      const engine = activeEngine(runId);
      if (engine) return engine.resetBudget('Reset by the user');
      if (!run.config.workspace.trim()) {
        return { ok: false, detail: 'The run has no project folder yet — choose one and start the run first.' };
      }
      const cfg = run.config.live!;
      const res = await resetEnvironmentBudget({
        runtime: cfg.runtime ?? 'python',
        workspace: path.resolve(run.config.workspace),
        envUrl: runEnvironmentUrl(run),
        cash: cfg.budgetCash ?? null,
      });
      // like the engine: the budget was reset for the current champion (a later start does not reset it again)
      const current = deps.getRun(runId);
      if (res.ok && current?.live) {
        current.live.budgetResetVersion = current.live.championVersion;
        save(current);
      }
      reportThreadEntry(deps, runId, eventThreadEntry(res.ok ? 'phase' : 'error', `Reset by the user: ${res.detail}`, opts.now()));
      return res;
    },

    async decideBaseProposal(runId, proposalId, decision) {
      const run = requireRun(runId);
      const now = opts.now();
      // throws BaseProposalError (404 / 409 / 400) before anything changes
      const proposal = decideBaseProposal(run, proposalId, decision, now);
      save(run);
      const { event, text } = baseDecisionEvent(proposal, decision);
      reportThreadEntry(deps, runId, eventThreadEntry(event, text, now));
      if (decision === 'approve' && proposal.field === 'rewardRules') {
        try {
          await rulesChanged(deps.getRun(runId) ?? run);
        } catch (err) {
          reportThreadEntry(
            deps,
            runId,
            eventThreadEntry('error', `The live engine could not take the approved reward rules: ${err instanceof Error ? err.message : String(err)}`, opts.now()),
          );
        }
      }
      return proposal;
    },
  };
  return controller;
}
