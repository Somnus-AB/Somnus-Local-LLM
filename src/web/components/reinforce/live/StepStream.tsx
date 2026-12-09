import { memo, useCallback, useEffect, useRef, useState } from 'react';
import { clsx } from 'clsx';
import { ChevronLeft, ChevronRight, LoaderCircle, RotateCw } from 'lucide-react';
import type { ReinforceRun } from '../../../../shared/protocol';
import type { LiveStep, RewardRule } from '../../../../shared/reinforce';
import { useLive } from '../../../state/liveStore';
import { Callout, JsonBlock, RewardChip, Segmented } from './liveParts';
import {
  breakdownShares,
  filterSteps,
  findRule,
  formatClock,
  formatCompact,
  formatReward,
  previewJson,
  signalRows,
  stepOutcome,
  stepTraded,
  type StepFilter,
} from './liveLogic';

/** Rows rendered in live mode (the store keeps more for the chart). */
const LIVE_ROWS = 150;

export interface StepStreamProps {
  run: ReinforceRun;
  steps: LiveStep[];
  totalSteps: number | null;
}

export function stepStreamDomId(runId: string): string {
  return `lc-rl-stream-${runId}`;
}

/**
 * Step stream: newest first, reward chip per step, the policy's reasoning inline (§12.1), breakdown by rule and the
 * signals it looked at on expand, paging through older steps. A thread link ("✓ 3 trades since") can focus it with
 * the TRADES filter and the last trade expanded.
 */
export function StepStream({ run, steps, totalSteps }: StepStreamProps) {
  const [filter, setFilter] = useState<StepFilter>('all');
  const [expanded, setExpanded] = useState<ReadonlySet<number>>(() => new Set());
  const history = useLive((s) => s.history[run.id]);
  const focus = useLive((s) => s.stepFocus[run.id]);
  const sectionRef = useRef<HTMLElement>(null);
  const rules = run.config.live?.rewardRules ?? [];
  const delay = run.autopilotState?.declaredRewardDelay ?? run.config.live?.rewardDelaySteps ?? 1;
  const mode: 'live' | 'history' = history ? 'history' : 'live';

  useEffect(() => () => useLive.getState().closeHistory(run.id), [run.id]);

  const toggle = useCallback((seq: number) => {
    setExpanded((prev) => {
      const next = new Set(prev);
      if (next.has(seq)) next.delete(seq);
      else next.add(seq);
      return next;
    });
  }, []);

  // A focus request from the run thread: apply the filter, expand the requested step and scroll into view.
  const focusNonce = focus?.nonce ?? 0;
  useEffect(() => {
    if (!focus) return;
    if (focus.filter) setFilter(focus.filter);
    if (history) useLive.getState().closeHistory(run.id);
    if (focus.at !== null) {
      const target = steps.find((s) => s.at === focus.at) ?? [...steps].reverse().find((s) => stepTraded(s) && s.at <= (focus.at as number));
      if (target) setExpanded((prev) => (prev.has(target.seq) ? prev : new Set(prev).add(target.seq)));
    }
    useLive.getState().clearStepFocus(run.id);
    window.requestAnimationFrame(() => sectionRef.current?.scrollIntoView({ block: 'start', behavior: 'smooth' }));
    // Only a new request (nonce) re-runs this; the steps and history are read at that moment.
  }, [focusNonce, run.id]);

  const source = mode === 'history' ? (history?.steps ?? []) : steps;
  const rows = filterSteps(source, filter).reverse();
  const visible = mode === 'live' ? rows.slice(0, LIVE_ROWS) : rows;

  const total = history?.total ?? totalSteps;
  const canOlder = mode === 'live' ? (total ?? steps.length) > 0 : !!history && history.offset > 0;
  const pageLabel =
    mode === 'history' && history && history.steps.length > 0
      ? `#${history.steps[0].seq}–#${history.steps[history.steps.length - 1].seq}${history.total !== null ? ` of ${formatCompact(history.total)}` : ''}`
      : null;

  return (
    <section ref={sectionRef} id={stepStreamDomId(run.id)} className="lc-rl-card lc-rl-stream" aria-label="Step stream">
      <header className="lc-rl-card-head">
        <div className="lc-rl-card-titles">
          <span className="lc-eyebrow">Step stream</span>
          {mode === 'live' ? (
            <span className="lc-rl-mono-faint">{total !== null ? `${formatCompact(total)} steps` : `${steps.length} recent`}</span>
          ) : (
            <span className="lc-hud-label lc-rl-hud">History {pageLabel ?? ''}</span>
          )}
        </div>
        <Segmented
          value={filter}
          ariaLabel="Filter steps"
          options={[
            { value: 'all', label: 'All' },
            { value: 'positive', label: '+' },
            { value: 'negative', label: '−' },
            { value: 'trades', label: 'Trades', title: 'Steps where the policy actually sent an order' },
            { value: 'errors', label: 'Errors' },
          ]}
          onChange={setFilter}
        />
        <div className="lc-rl-row lc-rl-stream-pager">
          {mode === 'history' && (
            <>
              <button
                type="button"
                className="lc-btn lc-btn-mono lc-rl-btn-sm"
                onClick={() => {
                  if (!history) return;
                  if (history.pageIndex === 0) useLive.getState().closeHistory(run.id);
                  else void useLive.getState().loadHistory(run.id, history.pageIndex - 1);
                }}
                disabled={!history || history.loading}
              >
                <ChevronLeft size={12} aria-hidden="true" />
                Newer
              </button>
              <button
                type="button"
                className="lc-btn lc-btn-mono lc-rl-btn-sm"
                onClick={() => useLive.getState().closeHistory(run.id)}
              >
                Live
              </button>
            </>
          )}
          <button
            type="button"
            className="lc-btn lc-btn-mono lc-rl-btn-sm"
            disabled={!canOlder || !!history?.loading}
            onClick={() => void useLive.getState().loadHistory(run.id, mode === 'history' && history ? history.pageIndex + 1 : 0)}
            title="Browse older steps"
          >
            {history?.loading && <LoaderCircle size={12} className="lc-spin" aria-hidden="true" />}
            {mode === 'live' ? 'History' : 'Older'}
            <ChevronRight size={12} aria-hidden="true" />
          </button>
        </div>
      </header>

      {history?.error && (
        <Callout
          tone="error"
          title="Couldn't load steps"
          action={
            <button
              type="button"
              className="lc-btn lc-btn-mono lc-rl-btn-sm"
              onClick={() => void useLive.getState().loadHistory(run.id, history.pageIndex)}
            >
              <RotateCw size={12} aria-hidden="true" />
              Retry
            </button>
          }
        >
          {history.error}
        </Callout>
      )}

      <div className="lc-rl-stream-cols" aria-hidden="true">
        <span>Seq</span>
        <span>Time</span>
        <span>Observation</span>
        <span>Action</span>
        <span>Policy</span>
        <span>Reward</span>
      </div>
      {visible.length === 0 ? (
        <p className="lc-rl-stream-empty">
          {source.length > 0
            ? filter === 'trades'
              ? 'No trades in these steps: the policy only held. Its reasoning on each step says why.'
              : 'No steps match this filter.'
            : mode === 'history'
              ? history?.loading
                ? 'Loading steps…'
                : 'No steps on this page.'
              : run.status === 'running'
                ? 'Waiting for the first observation…'
                : 'No steps yet. Steps appear once the feed runs and the champion policy acts.'}
        </p>
      ) : (
        <ol className={clsx('lc-rl-stream-list', mode === 'history' && 'is-history')}>
          {visible.map((step) => (
            <StepRow key={step.seq} step={step} rules={rules} delay={delay} open={expanded.has(step.seq)} onToggle={toggle} />
          ))}
        </ol>
      )}
      {mode === 'live' && rows.length > LIVE_ROWS && (
        <p className="lc-rl-stream-more">
          Showing the newest {LIVE_ROWS} of {rows.length} recent steps. Use History for older ones.
        </p>
      )}
    </section>
  );
}

function breakdownTitle(step: LiveStep, rules: RewardRule[]): string {
  if (step.error) return `Error: ${step.error}`;
  if (step.reward === null) return 'Reward not known yet';
  const lines = step.breakdown.map((b) => {
    const rule = findRule(rules, b.ruleId);
    return `${rule ? (rule.sign === '-' ? '−' : '+') : '·'} ${rule?.description || b.ruleId}: ${formatReward(b.value)}`;
  });
  return [`Reward ${formatReward(step.reward)}`, ...lines].join('\n');
}

const StepRow = memo(function StepRow({
  step,
  rules,
  delay,
  open,
  onToggle,
}: {
  step: LiveStep;
  rules: RewardRule[];
  delay: number;
  open: boolean;
  onToggle: (seq: number) => void;
}) {
  const outcome = stepOutcome(step);
  const shares = breakdownShares(step);
  const reasoning = typeof step.reasoning === 'string' && step.reasoning.trim() ? step.reasoning.trim() : null;
  const signals = open ? signalRows(step.signals) : [];
  const traded = stepTraded(step);
  return (
    <li className={clsx('lc-rl-srow', `is-${outcome}`, open && 'is-open', traded && 'is-traded', reasoning && 'has-why')}>
      <button
        type="button"
        className="lc-rl-srow-sum"
        aria-expanded={open}
        onClick={() => onToggle(step.seq)}
        title={breakdownTitle(step, rules)}
      >
        <span className="lc-rl-srow-seq">#{step.seq}</span>
        <span className="lc-rl-srow-time">{formatClock(step.at)}</span>
        <span className="lc-rl-srow-obs">{previewJson(step.observation, 96)}</span>
        <span className={clsx('lc-rl-srow-act', step.error && 'is-error')}>
          {traded && (
            <em className="lc-rl-srow-trade" title="The policy sent an order">
              trade
            </em>
          )}
          {step.error ? step.error : previewJson(step.action, 56)}
        </span>
        <span className="lc-rl-srow-ver">
          V{step.policyVersion}
          {step.shadow && <em title={`Shadow V${step.shadow.version}`}> · S{step.shadow.version}</em>}
        </span>
        <RewardChip value={step.reward} error={step.error} />
        {reasoning && (
          <span className="lc-rl-srow-why" title={reasoning}>
            {reasoning}
          </span>
        )}
      </button>
      {open && (
        <div className="lc-rl-srow-detail">
          {(reasoning || signals.length > 0) && (
            <div className="lc-rl-signals-box">
              {reasoning && (
                <p className="lc-rl-signals-why">
                  <span className="lc-rl-mini-label">Why</span>
                  {reasoning}
                </p>
              )}
              {signals.length > 0 ? (
                <table className="lc-rl-signals" aria-label="Signals the policy looked at">
                  <thead>
                    <tr>
                      <th scope="col">Signal</th>
                      <th scope="col">Value</th>
                    </tr>
                  </thead>
                  <tbody>
                    {signals.map((row) => (
                      <tr
                        key={row.key}
                        className={clsx(`is-${row.kind}`, row.crossed && 'is-crossed')}
                        title={row.crossed && row.thresholdKey ? `Crossed ${row.thresholdKey}` : undefined}
                      >
                        <th scope="row">{row.key}</th>
                        <td className={clsx(row.kind === 'boolean' && (row.value === '✓' ? 'is-true' : 'is-false'))}>
                          {row.value}
                          {row.crossed && (
                            <span className="lc-rl-signals-mark" aria-label="crossed its threshold">
                              ▲
                            </span>
                          )}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              ) : (
                reasoning && <p className="lc-rl-hint">The policy reported no named signals for this step.</p>
              )}
            </div>
          )}
          <div className="lc-rl-grid lc-rl-grid-2">
            <div>
              <span className="lc-rl-mini-label">Observation</span>
              <JsonBlock value={step.observation} maxHeight={240} />
            </div>
            <div>
              <span className="lc-rl-mini-label">Action · V{step.policyVersion}</span>
              <JsonBlock value={step.action} maxHeight={240} />
            </div>
          </div>
          {step.error && (
            <Callout tone="error" title="Step error">
              {step.error}
            </Callout>
          )}
          {step.reward === null && !step.error ? (
            <p className="lc-rl-hint">
              The reward is computed when observation #{step.seq + delay} arrives (reward delay {delay}).
            </p>
          ) : shares.length > 0 ? (
            <div>
              <span className="lc-rl-mini-label">Breakdown by rule</span>
              <ul className="lc-rl-breakdown">
                {shares.map((b) => {
                  const rule = findRule(rules, b.ruleId);
                  return (
                    <li key={b.ruleId}>
                      <span className={clsx('lc-rl-bd-sign', rule?.sign === '-' ? 'is-neg' : 'is-pos')}>
                        {rule ? (rule.sign === '-' ? '−' : '+') : '·'}
                      </span>
                      <span className="lc-rl-bd-desc" title={b.ruleId}>
                        {rule?.description || b.ruleId}
                      </span>
                      <span className="lc-rl-bd-bar" aria-hidden="true">
                        <span className={b.value < 0 ? 'is-neg' : 'is-pos'} style={{ width: `${Math.round(b.share * 100)}%` }} />
                      </span>
                      <span className="lc-rl-bd-val">{formatReward(b.value)}</span>
                    </li>
                  );
                })}
              </ul>
            </div>
          ) : null}
          {step.shadow && (
            <div className="lc-rl-srow-shadow">
              <span className="lc-rl-mini-label">Shadow challenger V{step.shadow.version} · counterfactual</span>
              <div className="lc-rl-srow-shadow-body">
                <code>{previewJson(step.shadow.action, 160)}</code>
                <RewardChip value={step.shadow.reward} />
              </div>
            </div>
          )}
        </div>
      )}
    </li>
  );
});
