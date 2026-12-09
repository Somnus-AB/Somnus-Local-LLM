import { useMemo, useState } from 'react';
import { clsx } from 'clsx';
import { LoaderCircle, Pencil, WandSparkles } from 'lucide-react';
import type { ReinforceRun } from '../../../../shared/protocol';
import type { RewardRule } from '../../../../shared/reinforce';
import { useLive } from '../../../state/liveStore';
import { useReinforce } from '../../../state/reinforceStore';
import { Callout, CopyButton } from './liveParts';
import { formatWeight, needsRewardApproval, rulesChange, sanitizeRules, validateRules } from './liveLogic';
import {
  REBASELINED_TEXT,
  RULES_DERIVED_HINT,
  derivedRulesView,
  isDerivedRule,
  markEditedRules,
  rewardAuditView,
  ruleDefinition,
} from './rulesLogic';
import { DerivedBadge, RulesEditor } from './RulesEditor';

export interface RewardRulesPanelProps {
  run: ReinforceRun;
  onReview: () => void;
}

const ENDED = new Set(['completed', 'stopped', 'failed']);

const AUDIT_CHIP: Record<'success' | 'danger' | 'default', string> = { success: 'is-ok', danger: 'is-bad', default: 'is-v-candidate' };

/** "Worked out from your objective + …" with the judge's explanation and DERIVE AGAIN (§14.1). */
export function DerivedRulesCard({ run, compact = false }: { run: ReinforceRun; compact?: boolean }) {
  const view = useMemo(() => derivedRulesView(run.live?.derivedRules ?? null), [run.live?.derivedRules]);
  const [open, setOpen] = useState(!compact);
  if (!view) return null;
  const explanation = view.explanation;
  return (
    <div className="lc-rl-derived" data-testid="derived-rules">
      <div className="lc-rl-derived-head">
        <DerivedBadge />
        <span className="lc-rl-derived-line" title={view.sources.join(', ') || undefined}>
          {view.line}
        </span>
        <DeriveAgainButton runId={run.id} />
      </div>
      {explanation &&
        (open ? (
          <p className="lc-rl-derived-text">{explanation}</p>
        ) : (
          <button type="button" className="lc-rl-link lc-rl-derived-more" onClick={() => setOpen(true)}>
            How it measures progress
          </button>
        ))}
    </div>
  );
}

/** Sends "Work out the reward rules again …" to the run chat. */
export function DeriveAgainButton({ runId, className }: { runId: string; className?: string }) {
  const [busy, setBusy] = useState(false);
  return (
    <button
      type="button"
      className={clsx('lc-btn lc-btn-mono lc-rl-btn-sm', className)}
      disabled={busy}
      title="Ask the run to work the rules out again from the objective and the project"
      onClick={() => {
        setBusy(true);
        void useReinforce
          .getState()
          .deriveRules(runId)
          .finally(() => setBusy(false));
      }}
      data-testid="derive-again"
    >
      {busy ? <LoaderCircle size={11} className="lc-spin" aria-hidden="true" /> : <WandSparkles size={11} aria-hidden="true" />}
      Derive again
    </button>
  );
}

/** Last reward-alignment verdict (ALIGNED / DEGENERATE / UNKNOWN) with the judge's note (§14.1). */
export function RewardAuditLine({ run }: { run: ReinforceRun }) {
  const view = useMemo(() => rewardAuditView(run.live?.rewardAudit ?? null), [run.live?.rewardAudit]);
  if (!view) return null;
  return (
    <div className={clsx('lc-rl-audit', `is-${view.tone}`)} title={view.title} data-testid="reward-audit">
      <span className="lc-rl-mini-label">Reward audit</span>
      <span className={clsx('lc-rl-chip', AUDIT_CHIP[view.tone])}>
        <span className="lc-rl-chip-dot" aria-hidden="true" />
        {view.verdict}
      </span>
      {view.note && <span className="lc-rl-audit-note">{view.note}</span>}
      {view.rebaselined && <span className="lc-rl-audit-rebase">{REBASELINED_TEXT}</span>}
    </div>
  );
}

/** Reward rules (edit weights / add rules), how they were derived, the audit and the generated reward function. */
export function RewardRulesPanel({ run, onReview }: RewardRulesPanelProps) {
  const rules = useMemo(() => run.config.live?.rewardRules ?? [], [run.config.live?.rewardRules]);
  const live = run.live ?? null;
  const saving = useLive((s) => s.busy[run.id] === 'rules');
  const [editing, setEditing] = useState<RewardRule[] | null>(null);
  const [showIssues, setShowIssues] = useState(false);

  const issues = useMemo(() => (editing && showIssues ? validateRules(editing) : []), [editing, showIssues]);
  const issueFor = (field: string) => issues.find((i) => i.field === field)?.message ?? null;
  const change = editing ? rulesChange(rules, editing) : 'none';
  const maxWeight = Math.max(1, ...rules.map((r) => r.weight));
  const ended = ENDED.has(run.status);
  const approval = needsRewardApproval(run);

  const save = async () => {
    if (!editing) return;
    const problems = validateRules(editing);
    if (problems.length > 0) {
      setShowIssues(true);
      return;
    }
    if (change === 'none') {
      setEditing(null);
      return;
    }
    const ok = await useLive.getState().updateRules(run.id, sanitizeRules(markEditedRules(rules, editing)));
    if (ok) {
      setEditing(null);
      setShowIssues(false);
    }
  };

  return (
    <section className="lc-rl-card lc-rl-rules-panel" aria-label="Reward rules">
      <header className="lc-rl-card-head">
        <div className="lc-rl-card-titles">
          <span className="lc-eyebrow">Reward rules</span>
          <span className="lc-rl-mono-faint">
            delay {run.config.live?.rewardDelaySteps ?? 1} · {run.config.live?.rewardMode ?? 'code'}
          </span>
        </div>
        {!editing && !ended && (
          <button type="button" className="lc-btn lc-btn-mono lc-rl-btn-sm" onClick={() => setEditing(rules.map((r) => ({ ...r })))}>
            <Pencil size={11} aria-hidden="true" />
            Edit
          </button>
        )}
      </header>

      {!editing && <DerivedRulesCard run={run} compact />}

      {editing ? (
        <div className="lc-rl-pad lc-rl-stack">
          <RulesEditor rules={editing} onChange={setEditing} issueFor={issueFor} disabled={saving} />
          {issueFor('rules') && (
            <p className="lc-rl-error" role="alert">
              {issueFor('rules')}
            </p>
          )}
          {change === 'weights' && (
            <Callout tone="info">Weight changes apply to future steps immediately.</Callout>
          )}
          {change === 'structure' && (
            <Callout tone="warning">
              Added or changed rules regenerate the reward function in the next learning cycle
              {run.config.yolo ? '.' : ', and it needs your approval again.'} Weight changes apply immediately. Reworded
              derived rules become yours.
            </Callout>
          )}
          <div className="lc-rl-row lc-rl-row-end">
            <button
              type="button"
              className="lc-btn lc-btn-ghost lc-btn-mono"
              onClick={() => {
                setEditing(null);
                setShowIssues(false);
              }}
              disabled={saving}
            >
              Cancel
            </button>
            <button type="button" className="lc-btn lc-btn-primary lc-btn-mono" onClick={() => void save()} disabled={saving}>
              {saving && <LoaderCircle size={12} className="lc-spin" aria-hidden="true" />}
              Save rules
            </button>
          </div>
        </div>
      ) : rules.length === 0 ? (
        <p className="lc-rl-hint lc-rl-pad" data-testid="rules-empty">
          {run.status === 'draft'
            ? RULES_DERIVED_HINT
            : 'No reward rules yet — the run works them out from the objective and the project.'}
        </p>
      ) : (
        <ul className="lc-rl-rule-view">
          {rules.map((r) => {
            const definition = ruleDefinition(r);
            return (
              <li key={r.id} className={clsx(r.sign === '-' ? 'is-neg' : 'is-pos', isDerivedRule(r) && 'is-derived')} data-source={r.source ?? 'user'}>
                <span className="lc-rl-rv-sign" aria-label={r.sign === '-' ? 'Penalty' : 'Reward'}>
                  {r.sign === '-' ? '−' : '+'}
                </span>
                <span className="lc-rl-rv-text">
                  <span className="lc-rl-rule-id">{r.id}</span>
                  {r.description}
                  {isDerivedRule(r) && <DerivedBadge className="lc-rl-rv-badge" />}
                  {definition && (
                    <span className="lc-rl-rv-def" title="How it's measured">
                      {definition}
                    </span>
                  )}
                </span>
                <span className="lc-rl-rv-weight" title={`Weight ${formatWeight(r.weight)}`}>
                  <span className="lc-rl-rv-bar" aria-hidden="true">
                    <span style={{ width: `${Math.max(4, (r.weight / maxWeight) * 100)}%` }} />
                  </span>
                  ×{formatWeight(r.weight)}
                </span>
              </li>
            );
          })}
        </ul>
      )}

      {!editing && <RewardAuditLine run={run} />}

      <div className={clsx('lc-rl-rewardfn', approval && 'is-pending')}>
        <div className="lc-rl-rewardfn-head">
          <span className="lc-rl-mini-label">Reward function</span>
          {!live?.rewardFunctionPath ? (
            <span className="lc-rl-chip is-v-candidate">
              <span className="lc-rl-chip-dot" aria-hidden="true" />
              Not generated yet
            </span>
          ) : live.rewardFunctionApproved ? (
            <span className="lc-rl-chip is-ok">
              <span className="lc-rl-chip-dot" aria-hidden="true" />
              Approved
            </span>
          ) : run.config.yolo ? (
            <span className="lc-rl-chip is-warn">
              <span className="lc-rl-chip-dot" aria-hidden="true" />
              Auto (YOLO)
            </span>
          ) : (
            <span className="lc-rl-chip is-warn">
              <span className="lc-rl-chip-dot" aria-hidden="true" />
              Waiting for approval
            </span>
          )}
        </div>
        {live?.rewardFunctionPath ? (
          <div className="lc-rl-version-path">
            <code title={live.rewardFunctionPath}>{live.rewardFunctionPath}</code>
            <CopyButton text={live.rewardFunctionPath} label="Copy the reward function path" />
          </div>
        ) : (
          <p className="lc-rl-hint">The builder writes it with tests for every rule during setup.</p>
        )}
        {live?.rewardFunctionPath && (
          <button
            type="button"
            className={clsx('lc-btn lc-btn-mono lc-rl-btn-block', approval ? 'lc-btn-primary lc-arrow' : '')}
            onClick={onReview}
          >
            {approval ? 'Review & approve' : 'View code'}
          </button>
        )}
      </div>
    </section>
  );
}
