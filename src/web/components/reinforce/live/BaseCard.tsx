import { useLayoutEffect, useRef, useState } from 'react';
import { clsx } from 'clsx';
import { Check, ChevronDown, ChevronRight, LoaderCircle, Lock, LockOpen, X } from 'lucide-react';
import type { ReinforceRun } from '../../../../shared/protocol';
import type { BaseProposal, LiveConfig } from '../../../../shared/reinforce';
import { useLive } from '../../../state/liveStore';
import { BaseFactMark } from './BaseFactsEditor';
import {
  APPROVE_WORDS_HINT,
  BASE_FIELD_LABELS,
  baseChangeLog,
  baseLimitsLine,
  baseLockOn,
  canApproveProposal,
  decidedBaseProposals,
  pendingBaseProposals,
  proposedValueView,
} from './baseLogic';
import { formatAgo } from './liveLogic';

function fullTime(at: number): string {
  return Number.isFinite(at) && at > 0 ? new Date(at).toLocaleString() : '';
}

/**
 * The BASE of a LIVE run on the dashboard (SPEC-PHASE3.md §19): the mission, the round limits, the base facts, the
 * changes the run proposes (APPROVE / REJECT) and the change log with the decided proposals.
 */
export function BaseCard({ run, cfg, now }: { run: ReinforceRun; cfg: LiveConfig; now: number }) {
  const mission = cfg.mission?.trim() ?? '';
  const limits = baseLimitsLine(cfg);
  const facts = cfg.baseFacts ?? [];
  const pending = pendingBaseProposals(run.live);
  const decided = decidedBaseProposals(run.live);
  const log = baseChangeLog(run.live);
  const locked = baseLockOn(cfg);
  const deciding = useLive((s) => s.busy[run.id] === 'base-proposal');
  const busy = useLive((s) => !!s.busy[run.id]);
  const [expanded, setExpanded] = useState(false);
  const [overflows, setOverflows] = useState(false);
  const [historyOpen, setHistoryOpen] = useState(false);
  const textRef = useRef<HTMLParagraphElement>(null);

  useLayoutEffect(() => {
    const el = textRef.current;
    if (!el || expanded) return;
    const measure = () => setOverflows(el.scrollHeight > el.clientHeight + 1);
    measure();
    if (typeof ResizeObserver === 'undefined') return;
    const observer = new ResizeObserver(measure);
    observer.observe(el);
    return () => observer.disconnect();
  }, [mission, expanded]);

  const historyCount = log.length + decided.length;

  return (
    <section className="lc-rl-card lc-rl-mission lc-rl-base" aria-label="Base" data-testid="base-card">
      <header className="lc-rl-card-head">
        <div className="lc-rl-card-titles">
          <span className="lc-eyebrow">Base</span>
          {pending.length > 0 && (
            <span className="lc-rl-base-count" title={`${pending.length} proposed ${pending.length === 1 ? 'change waits' : 'changes wait'} for you`}>
              {pending.length}
            </span>
          )}
          <span
            className={clsx('lc-rl-base-lock', locked ? 'is-locked' : 'is-open')}
            title={locked ? 'Only you change the base — the run proposes changes instead (SETTINGS → Base)' : 'Unlocked — the run may change the base itself'}
          >
            {locked ? <Lock size={10} aria-hidden="true" /> : <LockOpen size={10} aria-hidden="true" />}
            {locked ? 'Locked' : 'Unlocked'}
          </span>
        </div>
        {mission && (overflows || expanded) && (
          <button type="button" className="lc-rl-link lc-rl-mission-toggle" aria-expanded={expanded} onClick={() => setExpanded((v) => !v)}>
            {expanded ? 'Show less' : 'Show more'}
          </button>
        )}
      </header>

      {mission ? (
        <p ref={textRef} className={clsx('lc-rl-mission-text', !expanded && 'is-clamped')}>
          {mission}
        </p>
      ) : (
        <p className="lc-rl-hint lc-rl-base-pad">No mission yet — the run drafts it from your description at setup.</p>
      )}
      {limits && <p className="lc-rl-base-limits">{limits}</p>}

      {facts.length > 0 && (
        <ul className="lc-rl-base-facts" aria-label="Base facts">
          {facts.map((f) => (
            <li key={f.id}>
              <span className="lc-rl-base-fact-text">{f.text}</span>
              <span className="lc-rl-base-fact-meta">
                <span className="lc-rl-fact-source" title={`Source: ${f.source}`}>
                  {f.source}
                </span>
                <BaseFactMark fact={f} />
              </span>
            </li>
          ))}
        </ul>
      )}

      {pending.length > 0 && (
        <div className="lc-rl-base-section" data-testid="base-proposals">
          <span className="lc-rl-mini-label">Proposed changes</span>
          <ul className="lc-rl-base-proposals">
            {pending.map((p) => (
              <ProposalRow key={p.id} runId={run.id} proposal={p} now={now} disabled={busy} deciding={deciding} />
            ))}
          </ul>
        </div>
      )}

      {historyCount > 0 && (
        <div className="lc-rl-base-section lc-rl-base-history">
          <button type="button" className="lc-rl-base-history-toggle" aria-expanded={historyOpen} onClick={() => setHistoryOpen((v) => !v)}>
            {historyOpen ? <ChevronDown size={12} aria-hidden="true" /> : <ChevronRight size={12} aria-hidden="true" />}
            <span className="lc-rl-mini-label">Change log</span>
            <span className="lc-rl-mono-faint">{historyCount}</span>
          </button>
          {historyOpen && (
            <>
              {log.length > 0 ? (
                <ol className="lc-rl-base-log" aria-label="Applied base changes">
                  {log.map((c, i) => (
                    <li key={`${c.at}-${i}`}>
                      <span className="lc-rl-mono-faint" title={fullTime(c.at)}>
                        {formatAgo(c.at, now)}
                      </span>
                      <span className="lc-rl-base-by">{c.by}</span>
                      <span className="lc-rl-base-summary">{c.summary}</span>
                    </li>
                  ))}
                </ol>
              ) : (
                <p className="lc-rl-hint">No applied changes yet.</p>
              )}
              {decided.length > 0 && (
                <>
                  <span className="lc-rl-mini-label lc-rl-base-decided-label">Decided proposals</span>
                  <ol className="lc-rl-base-log is-decided" aria-label="Decided proposals">
                    {decided.map((p) => (
                      <li key={p.id} className={`is-${p.status}`}>
                        <span className="lc-rl-mono-faint" title={fullTime(p.decidedAt ?? p.at)}>
                          {formatAgo(p.decidedAt ?? p.at, now)}
                        </span>
                        <span className="lc-rl-base-by">{p.by}</span>
                        <span className="lc-rl-base-summary">
                          <span className={clsx('lc-rl-badge', p.status === 'approved' ? 'is-approved' : 'is-rejected')}>{p.status}</span> {p.summary}
                        </span>
                      </li>
                    ))}
                  </ol>
                </>
              )}
            </>
          )}
        </div>
      )}
    </section>
  );
}

function ProposalRow({
  runId,
  proposal,
  now,
  disabled,
  deciding,
}: {
  runId: string;
  proposal: BaseProposal;
  now: number;
  disabled: boolean;
  deciding: boolean;
}) {
  const [acting, setActing] = useState<'approve' | 'reject' | null>(null);
  const view = proposedValueView(proposal.field, proposal.proposed);
  const approvable = canApproveProposal(proposal);
  const decide = (decision: 'approve' | 'reject') => {
    setActing(decision);
    void useLive
      .getState()
      .decideBaseProposal(runId, proposal.id, decision)
      .finally(() => setActing(null));
  };
  return (
    <li className="lc-rl-base-proposal" data-field={proposal.field}>
      <div className="lc-rl-base-proposal-head">
        <span className="lc-rl-base-by">{proposal.by}</span>
        <span className="lc-rl-mono-faint" title={fullTime(proposal.at)}>
          {formatAgo(proposal.at, now)}
        </span>
        <span className="lc-rl-badge">{BASE_FIELD_LABELS[proposal.field]}</span>
      </div>
      <p className="lc-rl-base-summary">{proposal.summary}</p>
      {proposal.reason && <p className="lc-rl-base-reason">{proposal.reason}</p>}
      {view.words ? (
        <p className="lc-rl-hint lc-rl-base-words">A suggestion in words — no value to apply.</p>
      ) : (
        <ul className={clsx('lc-rl-base-value', proposal.field === 'rewardRules' && 'is-rules')} aria-label="Proposed value">
          {view.lines.map((line, i) => (
            <li key={i} className={line.sign === '+' ? 'is-pos' : line.sign ? 'is-neg' : undefined}>
              {line.sign && (
                <span className="lc-rl-rv-sign" aria-label={line.sign === '+' ? 'Reward' : 'Penalty'}>
                  {line.sign}
                </span>
              )}
              <span className="lc-rl-base-value-text">{line.text}</span>
            </li>
          ))}
        </ul>
      )}
      <div className="lc-rl-row lc-rl-row-end">
        <button type="button" className="lc-btn lc-btn-ghost lc-btn-mono lc-rl-btn-sm" disabled={disabled} onClick={() => decide('reject')}>
          {acting === 'reject' && deciding ? <LoaderCircle size={11} className="lc-spin" aria-hidden="true" /> : <X size={11} aria-hidden="true" />}
          Reject
        </button>
        {/* a disabled button shows no tooltip in every browser: the wrapper carries it */}
        <span className="lc-rl-base-approve" title={approvable ? undefined : APPROVE_WORDS_HINT}>
          <button
            type="button"
            className="lc-btn lc-btn-primary lc-btn-mono lc-rl-btn-sm"
            disabled={disabled || !approvable}
            title={approvable ? 'Apply this change to the base' : undefined}
            aria-description={approvable ? undefined : APPROVE_WORDS_HINT}
            onClick={() => decide('approve')}
          >
            {acting === 'approve' && deciding ? <LoaderCircle size={11} className="lc-spin" aria-hidden="true" /> : <Check size={11} aria-hidden="true" />}
            Approve
          </button>
        </span>
      </div>
    </li>
  );
}
