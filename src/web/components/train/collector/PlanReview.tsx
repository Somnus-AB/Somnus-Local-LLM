import { useState } from 'react';
import { clsx } from 'clsx';
import { Database, FolderOpen, Globe, Rss, Sparkles, Webhook, type LucideIcon } from 'lucide-react';
import type { CollectorPlan, CollectorPlanSource, CollectorSourceKind, DataCollector } from '../../../../shared/collector';
import { useTraining } from '../../../state/trainingStore';
import { formatEstimate, initialApproval, planEstimate, sourceKindLabel, toggleId } from './collectorLogic';

const KIND_ICONS: Record<CollectorSourceKind, LucideIcon> = {
  huggingface: Database,
  website: Globe,
  api: Webhook,
  rss: Rss,
  synthetic: Sparkles,
  local_folder: FolderOpen,
};

export function SourceKindIcon({ kind, size = 15 }: { kind: CollectorSourceKind; size?: number }) {
  const Icon = KIND_ICONS[kind] ?? Globe;
  return <Icon size={size} aria-hidden="true" />;
}

export const POLITE_NOTE =
  'The collector fetches only approved sources, honours robots.txt, waits at least 1 s between requests to the same host, identifies itself as SomnusAIDevTool-Collector/1.0, records each item’s licence and source URL, and skips logins, paywalls, CAPTCHAs and personal data.';

/** Plan review of a collector awaiting approval: sources checklist, example format, risks, APPROVE & BUILD →. */
export function PlanReview({ collector }: { collector: DataCollector }) {
  const plan = collector.plan;
  const busy = useTraining((s) => s.collectorBusy[collector.id] ?? null);
  const planKey = plan ? plan.sources.map((s) => s.id).join('|') : '';
  const [selected, setSelected] = useState<string[]>(() => initialApproval(plan));
  const [syncedKey, setSyncedKey] = useState(planKey);
  if (planKey !== syncedKey) {
    // A new plan arrived (re-planned): start from its own approval flags.
    setSyncedKey(planKey);
    setSelected(initialApproval(plan));
  }
  if (!plan) return null;

  const estimate = planEstimate(plan.sources, selected);
  const estimateText = [
    estimate.items > 0 ? formatEstimate(estimate.items) : '',
    estimate.unknown > 0 ? `${estimate.unknown} source${estimate.unknown === 1 ? '' : 's'} without an estimate` : '',
  ]
    .filter(Boolean)
    .join(' + ');

  return (
    <div className="lc-tr-plan" aria-label="Plan review">
      <div className="lc-tr-plan-head">
        <span className="lc-eyebrow">Plan review</span>
        <span className="lc-tr-muted lc-mono">
          {selected.length} of {plan.sources.length} source{plan.sources.length === 1 ? '' : 's'} selected
        </span>
      </div>
      {plan.summary && <p className="lc-tr-plan-summary">{plan.summary}</p>}
      <SourceList sources={plan.sources} selected={selected} onToggle={(id) => setSelected((ids) => toggleId(ids, id))} disabled={!!busy} />
      <PlanFacts plan={plan} />
      <p className="lc-tr-note">{POLITE_NOTE}</p>
      <div className="lc-tr-plan-foot">
        <span className="lc-tr-muted lc-mono">{estimateText}</span>
        <span className="lc-tr-spacer" />
        <button
          type="button"
          className="lc-btn lc-btn-primary lc-tr-arrowbtn"
          disabled={selected.length === 0 || !!busy}
          onClick={() => void useTraining.getState().approveCollector(collector.id, selected)}
          title={selected.length === 0 ? 'Select at least one source' : undefined}
        >
          {busy === 'approve' ? 'Approving…' : 'Approve & build →'}
        </button>
      </div>
    </div>
  );
}

function SourceList({
  sources,
  selected,
  onToggle,
  disabled,
}: {
  sources: CollectorPlanSource[];
  selected?: string[];
  onToggle?: (id: string) => void;
  disabled?: boolean;
}) {
  const selectable = !!selected && !!onToggle;
  return (
    <ul className="lc-tr-plan-sources">
      {sources.map((src) => {
        const on = selectable ? selected.includes(src.id) : src.approved;
        const body = (
          <>
            <span className="lc-tr-plan-icon">
              <SourceKindIcon kind={src.kind} />
            </span>
            <span className="lc-tr-plan-main">
              <span className="lc-tr-plan-top">
                <span className="lc-hud-label">{sourceKindLabel(src.kind)}</span>
                <span className="lc-tr-plan-target lc-mono" title={src.target}>
                  {src.target}
                </span>
              </span>
              {src.why && <span className="lc-tr-plan-why">{src.why}</span>}
            </span>
            <span className="lc-tr-plan-est lc-mono">{formatEstimate(src.estimatedItems)}</span>
          </>
        );
        return (
          <li key={src.id}>
            {selectable ? (
              <label className={clsx('lc-tr-plan-source', on && 'is-checked', disabled && 'is-disabled')}>
                <input type="checkbox" checked={on} onChange={() => onToggle(src.id)} disabled={disabled} />
                {body}
              </label>
            ) : (
              <div className={clsx('lc-tr-plan-source is-static', !on && 'is-skipped')}>
                <span className="lc-tr-plan-flag lc-mono" title={on ? 'Approved' : 'Not approved'}>
                  {on ? '✓' : '—'}
                </span>
                {body}
              </div>
            )}
          </li>
        );
      })}
    </ul>
  );
}

function PlanFacts({ plan }: { plan: CollectorPlan }) {
  return (
    <>
      {plan.exampleFormat && (
        <div className="lc-tr-plan-format">
          <span className="lc-hud-label">Example format</span>
          <span>{plan.exampleFormat}</span>
        </div>
      )}
      {plan.risks.length > 0 && (
        <div className="lc-tr-plan-risks">
          <span className="lc-eyebrow">Risks &amp; notes</span>
          <ul>
            {plan.risks.map((risk, i) => (
              <li key={i}>{risk}</li>
            ))}
          </ul>
        </div>
      )}
    </>
  );
}

/** The plan after approval (read-only, collapsible). */
export function ApprovedPlan({ plan }: { plan: CollectorPlan }) {
  const approved = plan.sources.filter((s) => s.approved).length;
  return (
    <details className="lc-tr-plan-approved">
      <summary>
        <span className="lc-eyebrow">Plan</span>
        <span className="lc-tr-muted lc-mono">
          {approved} of {plan.sources.length} source{plan.sources.length === 1 ? '' : 's'} approved
        </span>
      </summary>
      <div className="lc-tr-plan">
        {plan.summary && <p className="lc-tr-plan-summary">{plan.summary}</p>}
        <SourceList sources={plan.sources} />
        <PlanFacts plan={plan} />
      </div>
    </details>
  );
}
