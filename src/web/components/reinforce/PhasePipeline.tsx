import { clsx } from 'clsx';
import { Check } from 'lucide-react';
import type { ReinforceRun } from '../../../shared/protocol';
import { MiniRing } from './brandParts';
import { activeIteration, phaseLabel, pipelineSteps } from './reinforceLogic';

/** SETUP → PLAN → BUILD → EVALUATE → LEARN with the current step highlighted by a rotating tick ring. */
export function PhasePipeline({ run }: { run: ReinforceRun }) {
  const steps = pipelineSteps(run.status, run.phase);
  const current = activeIteration(run);
  const detail =
    run.status === 'running'
      ? run.phaseDetail?.trim() || `${phaseLabel(run.phase)}…`
      : run.status === 'paused'
        ? run.phaseDetail?.trim() || 'Paused. Resume to continue with the next iteration.'
        : run.status === 'draft'
          ? 'Not started yet.'
          : null;
  const waiting = run.status === 'running' && /approval|permission/i.test(run.phaseDetail ?? '');

  return (
    <section className="lc-rf-pipeline" aria-label="Run phase">
      <ol className="lc-rf-steps">
        {steps.map((step, i) => (
          <li
            key={step.id}
            className={clsx('lc-rf-step', `is-${step.state}`)}
            aria-current={step.state === 'active' ? 'step' : undefined}
          >
            <span className="lc-rf-step-glyph" aria-hidden="true">
              {step.state === 'active' ? (
                <MiniRing size={18} spinning />
              ) : step.state === 'done' ? (
                <Check size={13} strokeWidth={2.4} />
              ) : (
                String(i + 1).padStart(2, '0')
              )}
            </span>
            <span className="lc-rf-step-label">{step.label}</span>
            {step.state === 'skipped' && <span className="lc-visually-hidden"> (skipped for the baseline)</span>}
          </li>
        ))}
      </ol>
      {(detail || current) && (
        <div className={clsx('lc-rf-pipeline-detail', waiting && 'is-waiting')}>
          {current && (
            <span className="lc-rf-hud">
              {current.index === 0 ? 'Baseline' : `Iteration ${current.index} / ${run.config.maxIterations}`}
            </span>
          )}
          {detail && (
            <span className="lc-rf-pipeline-text" role="status" aria-live="polite">
              {detail}
            </span>
          )}
        </div>
      )}
    </section>
  );
}
