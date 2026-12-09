import { useState } from 'react';
import { clsx } from 'clsx';
import { LoaderCircle } from 'lucide-react';
import type { ReinforceRun } from '../../../../shared/protocol';
import type { LiveBudgetResetResult } from '../../../../shared/reinforce';
import { useLive } from '../../../state/liveStore';
import { MiniRing } from '../brandParts';
import {
  canLearnNow,
  findVersion,
  formatAgo,
  formatIn,
  formatReward,
  learnTriggerText,
  livePhaseLabel,
  livePipeline,
} from './liveLogic';

/** Newest pending chat instructions listed (older ones are counted). */
const PENDING_SHOWN = 3;

export interface LearningCyclePanelProps {
  run: ReinforceRun;
  now: number;
}

/**
 * Learning cycle status: loop pipeline, current phase detail, next cycle countdown, shadow progress, LEARN NOW and
 * RESET PAPER BUDGET (with an inline confirmation).
 */
export function LearningCyclePanel({ run, now }: LearningCyclePanelProps) {
  const busy = useLive((s) => s.busy[run.id] === 'learn-now');
  const resetBusy = useLive((s) => s.busy[run.id] === 'reset-budget');
  const [confirmReset, setConfirmReset] = useState(false);
  const [resetResult, setResetResult] = useState<LiveBudgetResetResult | null>(null);
  const hasWorkspace = !!run.config.workspace?.trim();
  const live = run.live ?? null;
  const cfg = run.config.live ?? null;
  const check = canLearnNow(run);
  const running = run.status === 'running';
  const challenger = live ? findVersion(run, live.challengerVersion) : null;
  const champion = live ? findVersion(run, live.championVersion) : null;
  const learning = !!live?.learning;
  const pending = run.pendingInstructions ?? [];

  let next = '—';
  if (running && live && cfg) {
    if (learning) next = 'In progress';
    else if (live.nextLearnAt !== null) next = formatIn(live.nextLearnAt - now);
    else if (cfg.learnEveryObservations !== null) next = `After ${cfg.learnEveryObservations} observations`;
    else if (cfg.learnEveryMinutes === null) next = 'Manual';
  }

  const shadowTarget = cfg?.shadowObservations ?? 0;
  const shadowProgress =
    challenger && challenger.status === 'shadow' && shadowTarget > 0 ? Math.min(1, challenger.shadowSteps / shadowTarget) : null;

  return (
    <section className="lc-rl-card lc-rl-cycle" aria-label="Learning cycle">
      <header className="lc-rl-card-head">
        <div className="lc-rl-card-titles">
          <span className="lc-eyebrow">Learning cycle</span>
          {learning && <MiniRing size={13} spinning />}
        </div>
      </header>

      <ol className="lc-rl-pipeline" aria-label="Loop">
        {livePipeline(run).map((s) => (
          <li key={s.id} className={clsx('lc-rl-pipe', `is-${s.state}`)} aria-current={s.state === 'active' ? 'step' : undefined}>
            <span className="lc-rl-pipe-mark" aria-hidden="true">
              {s.state === 'active' ? <MiniRing size={11} spinning /> : null}
            </span>
            {s.label}
          </li>
        ))}
      </ol>

      <div className="lc-rl-pad">
        <p className="lc-rl-cycle-phase">{run.status === 'running' ? livePhaseLabel(run.phase) : run.status === 'draft' ? 'Not started' : livePhaseLabel(run.phase === 'paused' ? 'paused' : run.phase)}</p>
        {run.phaseDetail && <p className="lc-rl-cycle-detail">{run.phaseDetail}</p>}
      </div>

      {pending.length > 0 && (
        <div className="lc-rl-pad lc-rl-pending" aria-label="Instructions from the chat">
          <span className="lc-rl-mini-label">
            From chat · {run.status === 'running' || run.status === 'paused' ? 'next improvement cycle' : 'when the run continues'}
          </span>
          <ul>
            {pending.slice(-PENDING_SHOWN).map((p) => (
              <li key={p.id} title={p.text}>
                {p.text}
              </li>
            ))}
          </ul>
          {pending.length > PENDING_SHOWN && (
            <span className="lc-rl-mono-faint">
              +{pending.length - PENDING_SHOWN} earlier {pending.length - PENDING_SHOWN === 1 ? 'instruction' : 'instructions'}
            </span>
          )}
        </div>
      )}

      {shadowProgress !== null && challenger && (
        <div className="lc-rl-pad lc-rl-shadow-progress">
          <div className="lc-rl-row lc-rl-row-between">
            <span className="lc-rl-mini-label">
              V{challenger.version} in shadow · {challenger.shadowSteps} / {shadowTarget}
            </span>
            <span className="lc-rl-mono-faint">
              {formatReward(challenger.shadowReward)} vs {formatReward(champion?.liveReward ?? null)}
            </span>
          </div>
          <div className="lc-rl-progress" role="progressbar" aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(shadowProgress * 100)}>
            <span style={{ width: `${shadowProgress * 100}%` }} />
          </div>
        </div>
      )}

      <dl className="lc-rl-facts">
        <div>
          <dt>Next cycle</dt>
          <dd>{next}</dd>
        </div>
        <div>
          <dt>Last cycle</dt>
          <dd>{formatAgo(live?.lastLearnAt ?? null, now)}</dd>
        </div>
        <div>
          <dt>Trigger</dt>
          <dd>{cfg ? learnTriggerText(cfg) : '—'}</dd>
        </div>
        <div>
          <dt>Promote when</dt>
          <dd>
            {cfg
              ? `Replay +${cfg.promoteMarginPct}% vs champion${cfg.shadowChallenger ? `, then ${cfg.shadowObservations} shadow observations` : ''}`
              : '—'}
          </dd>
        </div>
        <div>
          <dt>Versions</dt>
          <dd>
            {live?.versions.length ?? 0}
            {cfg?.maxPolicyVersions ? ` / ${cfg.maxPolicyVersions}` : ''}
          </dd>
        </div>
      </dl>

      <div className="lc-rl-pad lc-rl-cycle-actions">
        <button
          type="button"
          className="lc-btn lc-btn-mono lc-arrow lc-rl-btn-block"
          disabled={!check.ok || busy}
          title={check.reason ?? 'Start an improvement cycle now'}
          onClick={() => void useLive.getState().learnNow(run.id)}
        >
          {busy && <LoaderCircle size={12} className="lc-spin" aria-hidden="true" />}
          Learn now
        </button>
        <p className="lc-rl-hint">
          {check.ok ? 'Needs at least 30 rewarded steps.' : running ? check.reason : 'Available while the run is running.'}
        </p>
        {confirmReset ? (
          <div className="lc-rl-budget-confirm" role="group" aria-label="Confirm the paper budget reset">
            <p className="lc-rl-hint">
              Wipe the paper account back to {typeof cfg?.budgetCash === 'number' ? `$${cfg.budgetCash}` : 'the default'}? Open positions are
              closed.
            </p>
            <div className="lc-rl-row">
              <button
                type="button"
                className="lc-btn lc-btn-danger lc-btn-mono lc-rl-btn-sm"
                disabled={resetBusy}
                onClick={async () => {
                  setConfirmReset(false);
                  const result = await useLive.getState().resetBudget(run.id);
                  if (result) setResetResult(result);
                }}
              >
                Reset
              </button>
              <button type="button" className="lc-btn lc-btn-mono lc-rl-btn-sm" onClick={() => setConfirmReset(false)}>
                Cancel
              </button>
            </div>
          </div>
        ) : (
          <button
            type="button"
            className="lc-btn lc-btn-mono lc-rl-btn-block"
            disabled={!hasWorkspace || resetBusy}
            title={hasWorkspace ? "Wipe the environment's paper account back to its starting budget" : 'Choose a project folder first'}
            onClick={() => {
              setResetResult(null);
              setConfirmReset(true);
            }}
          >
            {resetBusy && <LoaderCircle size={12} className="lc-spin" aria-hidden="true" />}
            Reset paper budget
          </button>
        )}
        {resetResult && (
          <p className={clsx('lc-rl-hint lc-rl-budget-result', !resetResult.ok && 'lc-rl-warn-text')} role="status">
            {resetResult.detail}
          </p>
        )}
      </div>
    </section>
  );
}
