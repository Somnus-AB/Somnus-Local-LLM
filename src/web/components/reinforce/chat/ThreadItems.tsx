import { memo, useEffect, useState } from 'react';
import { clsx } from 'clsx';
import {
  ArrowUpRight,
  Check,
  ChevronDown,
  Hammer,
  HeartPulse,
  ListChecks,
  LoaderCircle,
  MonitorPlay,
  Play,
  Power,
  RotateCcw,
  RotateCw,
  ScrollText,
  Settings2,
  Sparkles,
  TriangleAlert,
} from 'lucide-react';
import type { ReinforceIteration, ReinforceRun } from '../../../../shared/protocol';
import type { LivePolicyStatus, LivePolicyVersion, RewardRule } from '../../../../shared/reinforce';
import { socket } from '../../../api/ws';
import { formatDuration, shortModelName } from '../../../lib/format';
import { selectLiveData, useLive } from '../../../state/liveStore';
import { useReinforce } from '../../../state/reinforceStore';
import { useApp } from '../../../state/store';
import { Markdown } from '../../messages';
import { AuditMark } from '../AuditParts';
import { MiniRing } from '../brandParts';
import { useNow } from '../hooks';
import { IterationDetails, iterationRowState, type IterationRowState } from '../IterationTimeline';
import {
  VERSION_STATUS_LABELS,
  formatPct,
  formatReward as formatLiveReward,
  formatWeight,
  versionAction,
  versionReplayDelta,
} from '../live/liveLogic';
import { draftRulesHint, rebuiltEventView, ruleDefinition, type RulesEvent } from '../live/rulesLogic';
import { formatDelta, formatScore, iterationDurationMs, phaseLabel, runKind, shortCommit, statusLabel } from '../reinforceLogic';
import {
  autopilotEventView,
  formatCountdown,
  pendingRetry,
  type AutopilotEvent,
  type InstructionImpactView,
} from './autopilotLogic';
import type { RunChatActions } from './chatTypes';
import {
  activityView,
  clockTime,
  describePatch,
  fieldAvailability,
  fieldLabel,
  fullDateTime,
  liveMetricsLine,
  patchEnablesLiveActions,
  patchKeys,
  type CoordinatorEntry,
  type EventTone,
  type OutboxMessage,
  type UserEntry,
  type UserEntryState,
} from './threadLogic';

function firstLine(text: string): string {
  return text.trim().split(/\r?\n/)[0]?.trim() ?? '';
}

function Time({ at }: { at: number }) {
  return (
    <time className="lc-rf-msg-time" dateTime={Number.isFinite(at) ? new Date(at).toISOString() : undefined} title={fullDateTime(at)}>
      {clockTime(at)}
    </time>
  );
}

/** When a pending instruction will be used, by run kind and status. */
export function pendingHint(run: ReinforceRun): string {
  if (run.status === 'draft') return 'Used when the run starts';
  if (run.status === 'completed' || run.status === 'stopped' || run.status === 'failed') return 'Used when you start it again';
  return runKind(run) === 'live' ? 'Picked up in the next improvement cycle' : 'Picked up at the next iteration';
}

// ───────────────────────────── messages ─────────────────────────────

function sameImpact(a: InstructionImpactView | null, b: InstructionImpactView | null): boolean {
  if (a === b) return true;
  if (!a || !b) return false;
  return a.text === b.text && a.traded === b.traded && a.lastTradeAt === b.lastTradeAt && a.sinceVersion === b.sinceVersion;
}

export const UserBubble = memo(
  function UserBubble({
    entry,
    state,
    hint,
    runId,
    impact,
  }: {
    entry: UserEntry;
    state: UserEntryState;
    hint: string;
    runId: string;
    /** §12.3: live counters of an applied instruction (null = not tracked) */
    impact: InstructionImpactView | null;
  }) {
    const showImpact = state === 'applied' && impact !== null;
    return (
      <div className="lc-user lc-rf-msg-user">
        <div className="lc-user-bubble">
          <div className="lc-user-text">{entry.text}</div>
        </div>
        <div className="lc-rf-msg-meta">
          <Time at={entry.at} />
          {state === 'applied' && !showImpact && (
            <span className="lc-rf-msg-chip is-applied" title={entry.appliedAt ? `Applied ${fullDateTime(entry.appliedAt)}` : undefined}>
              <Check size={10} strokeWidth={2.6} aria-hidden="true" />
              {entry.appliedIn ? `Applied in ${entry.appliedIn}` : 'Applied'}
            </span>
          )}
          {state === 'pending' && (
            <span className="lc-rf-msg-chip is-pending" title={hint}>
              Pending · {hint.toLowerCase()}
            </span>
          )}
        </div>
        {showImpact && <InstructionImpactLine runId={runId} entry={entry} impact={impact} />}
      </div>
    );
  },
  (a, b) => a.entry === b.entry && a.state === b.state && a.hint === b.hint && a.runId === b.runId && sameImpact(a.impact, b.impact),
);

/**
 * "Applied in v4 · 0 trades since (312 steps)" under an applied instruction, updating live; once the champion traded
 * it flips to "✓ N trades since" with a link to the step stream (filtered to trades, the last trade expanded).
 */
function InstructionImpactLine({ runId, entry, impact }: { runId: string; entry: UserEntry; impact: InstructionImpactView }) {
  const reveal = () => {
    useReinforce.getState().openPanel('dashboard');
    useLive.getState().focusSteps(runId, { filter: 'trades', at: impact.lastTradeAt });
  };
  return (
    <div
      className={clsx('lc-rf-impact', impact.traded ? 'is-traded' : 'is-waiting')}
      role="status"
      aria-live="off"
      title={entry.appliedAt ? `Applied ${fullDateTime(entry.appliedAt)}` : undefined}
    >
      <Check size={10} strokeWidth={2.6} aria-hidden="true" />
      <span className="lc-rf-impact-text">{impact.text}</span>
      {impact.traded && (
        <button type="button" className="lc-rf-link lc-rf-impact-link" onClick={reveal} title="Show the trades in the step stream">
          {impact.lastTradeAt ? `last ${clockTime(impact.lastTradeAt)}` : 'show'}
          <ArrowUpRight size={11} aria-hidden="true" />
        </button>
      )}
    </div>
  );
}

export function OutboxBubble({ runId, message }: { runId: string; message: OutboxMessage }) {
  const failed = message.status === 'failed';
  return (
    <div className={clsx('lc-user lc-rf-msg-user', failed && 'is-failed')}>
      <div className="lc-user-bubble">
        <div className="lc-user-text">{message.text}</div>
      </div>
      <div className="lc-rf-msg-meta">
        {failed ? (
          <>
            <span className="lc-rf-msg-chip is-failed" title={message.error ?? undefined}>
              <TriangleAlert size={10} aria-hidden="true" />
              Not sent{message.error ? ` · ${message.error}` : ''}
            </span>
            <button type="button" className="lc-rf-link" onClick={() => void useReinforce.getState().retryMessage(runId, message.id)}>
              Retry
            </button>
            <button type="button" className="lc-rf-link" onClick={() => useReinforce.getState().discardMessage(runId, message.id)}>
              Discard
            </button>
          </>
        ) : (
          <span className="lc-rf-msg-chip">
            <LoaderCircle size={10} className="lc-spin" aria-hidden="true" />
            Sending
          </span>
        )}
      </div>
    </div>
  );
}

export const CoordinatorReply = memo(function CoordinatorReply({
  run,
  entry,
  onApply,
}: {
  run: ReinforceRun;
  entry: CoordinatorEntry;
  onApply: (entry: CoordinatorEntry) => void;
}) {
  const model = run.config.judgeModel || run.config.builderModel;
  const thinking = !!entry.pending && !entry.text.trim();
  return (
    <article className={clsx('lc-rf-msg-coord', entry.pending && 'is-pending')} aria-busy={entry.pending || undefined}>
      <header className="lc-rf-msg-coord-head">
        <span className="lc-rf-msg-avatar" aria-hidden="true">
          <MiniRing size={14} spinning={!!entry.pending} />
        </span>
        <span className="lc-rf-eyebrow">Coordinator</span>
        {model && <span className="lc-rf-mono-faint">{shortModelName(model)}</span>}
        <Time at={entry.at} />
      </header>
      {thinking ? (
        <p className="lc-rf-msg-thinking">Thinking about your message…</p>
      ) : (
        <div className="lc-rf-msg-coord-body">
          <Markdown content={entry.text} />
        </div>
      )}
      {entry.configPatch && entry.patchState && <PatchCard run={run} entry={entry} onApply={onApply} />}
    </article>
  );
});

function PatchCard({ run, entry, onApply }: { run: ReinforceRun; entry: CoordinatorEntry; onApply: (entry: CoordinatorEntry) => void }) {
  const busy = useReinforce((s) => s.patchBusy[entry.id]);
  const proposed = entry.patchState === 'proposed';
  const fields = describePatch(entry.configPatch, run.config, proposed);
  if (fields.length === 0) return null;
  const blocked = proposed
    ? patchKeys(entry.configPatch, run.config).filter((k) => fieldAvailability(run.status, k).disabled)
    : [];
  const blockedReason = blocked.length > 0 ? fieldAvailability(run.status, blocked[0]).reason : null;
  const liveActions = proposed && patchEnablesLiveActions(entry.configPatch, run.config);
  const title = proposed ? 'Proposed settings change' : entry.patchState === 'applied' ? 'Settings changed' : 'Change dismissed';

  return (
    <section className={clsx('lc-rf-patch', `is-${entry.patchState}`)} aria-label={title}>
      <header className="lc-rf-patch-head">
        <Settings2 size={12} aria-hidden="true" />
        <span className="lc-rf-eyebrow">{title}</span>
        <span className="lc-rf-card-meta">
          {fields.length} {fields.length === 1 ? 'field' : 'fields'}
        </span>
      </header>
      <dl className="lc-rf-patch-fields">
        {fields.map((f) => (
          <div key={f.key} className={clsx('lc-rf-patch-row', f.unchanged && 'is-unchanged')}>
            <dt>{f.label}</dt>
            <dd>
              {f.from !== null && !f.unchanged && (
                <>
                  <del>{f.from}</del>
                  <span className="lc-rf-patch-arrow" aria-label="changes to">
                    →
                  </span>
                </>
              )}
              <ins>{f.to}</ins>
              {f.unchanged && <span className="lc-rf-patch-same">already set</span>}
            </dd>
          </div>
        ))}
      </dl>
      {liveActions && (
        <div className="lc-rf-callout is-error" role="note">
          <TriangleAlert size={14} aria-hidden="true" />
          <span>
            Live actions: the policy may place orders, send messages or change systems. You are responsible for what it
            does.
          </span>
        </div>
      )}
      {proposed && (
        <footer className="lc-rf-patch-actions">
          {blocked.length > 0 && (
            <span className="lc-rf-hint">
              {blocked.map(fieldLabel).join(', ')}: {blockedReason?.toLowerCase()}.
            </span>
          )}
          <button
            type="button"
            className="lc-rf-btn lc-rf-btn-sm lc-rf-btn-ghost"
            disabled={!!busy}
            onClick={() => void useReinforce.getState().resolvePatch(run.id, entry.id, 'dismiss')}
          >
            {busy === 'dismiss' && <LoaderCircle size={12} className="lc-spin" aria-hidden="true" />}
            Dismiss
          </button>
          <button
            type="button"
            className="lc-rf-btn lc-rf-btn-sm lc-rf-btn-primary"
            disabled={!!busy || blocked.length > 0}
            onClick={() => onApply(entry)}
          >
            {busy === 'apply' && <LoaderCircle size={12} className="lc-spin" aria-hidden="true" />}
            Apply
            <span className="lc-rf-arrow" aria-hidden="true" />
          </button>
        </footer>
      )}
    </section>
  );
}

// ───────────────────────────── events & cards ─────────────────────────────

export const EventRow = memo(function EventRow({
  at,
  label,
  text,
  tone,
}: {
  at: number;
  label: string | null;
  text: string;
  tone: EventTone;
}) {
  const body = text.trim();
  return (
    <div className={clsx('lc-rf-evt', tone !== 'default' && `is-${tone}`)} role="note">
      <span className="lc-rf-evt-line" aria-hidden="true" />
      <span className="lc-rf-evt-body">
        <Time at={at} />
        {label && <span className="lc-rf-evt-label">{label}</span>}
        {body && body.toLowerCase() !== label?.toLowerCase() && <span className="lc-rf-evt-text">{body}</span>}
      </span>
      <span className="lc-rf-evt-line" aria-hidden="true" />
    </div>
  );
});

const AUTOPILOT_EVENT_ICONS: Record<AutopilotEvent, typeof RotateCw> = {
  auto_resumed: Power,
  retry: RotateCw,
  self_heal: HeartPulse,
};

/**
 * Autopilot events (§13.2) as distinct mono rows: RESUMED AFTER RESTART / RETRY / SELF-HEALED with the reason and,
 * for the latest retry of a running run, a live countdown to the next attempt.
 */
export const AutopilotEventRow = memo(function AutopilotEventRow({
  at,
  kind,
  text,
  nextRetryAt,
}: {
  at: number;
  kind: AutopilotEvent;
  text: string;
  /** Only for the latest retry row of a running run */
  nextRetryAt: number | null;
}) {
  const now = useNow(1000, nextRetryAt !== null);
  const view = autopilotEventView(kind, text, nextRetryAt, now);
  const Icon = AUTOPILOT_EVENT_ICONS[kind];
  return (
    <div className={clsx('lc-rf-autoevt', `is-${kind}`, `is-${view.tone}`)} role="note" data-event={kind}>
      <span className="lc-rf-autoevt-icon" aria-hidden="true">
        <Icon size={12} className={clsx(kind === 'retry' && view.countdown === null && 'lc-spin-slow')} />
      </span>
      <span className="lc-rf-autoevt-body">
        <span className="lc-rf-autoevt-label">{view.label}</span>
        {view.text && <span className="lc-rf-autoevt-text">{view.text}</span>}
      </span>
      {view.countdown !== null ? (
        <span className="lc-rf-autoevt-next" title={view.dueText ?? undefined}>
          {view.countdown === 'now' ? 'Retrying now' : `Next attempt in ${view.countdown}`}
        </span>
      ) : (
        <Time at={at} />
      )}
    </div>
  );
});

const RULES_EVENT_ICONS: Record<RulesEvent, typeof Sparkles> = {
  rules_derived: Sparkles,
  rules_changed: ListChecks,
};

/**
 * `rules_derived` / `rules_changed` events (§14.1) as distinct mono rows: RULES DERIVED / RULES CHANGED with the
 * engine's text and, for the latest one, the derived rules the run currently uses.
 */
export const RulesEventRow = memo(function RulesEventRow({
  at,
  kind,
  label,
  text,
  rules,
}: {
  at: number;
  kind: RulesEvent;
  label: string | null;
  text: string;
  /** The run's current derived rules — only for the latest rules event */
  rules: readonly RewardRule[] | null;
}) {
  const Icon = RULES_EVENT_ICONS[kind];
  const body = text.trim();
  const heading = label ?? (kind === 'rules_derived' ? 'Rules derived' : 'Rules changed');
  return (
    <div className={clsx('lc-rf-autoevt lc-rf-rulesevt is-info', `is-${kind}`)} role="note" data-event={kind}>
      <span className="lc-rf-autoevt-icon" aria-hidden="true">
        <Icon size={12} />
      </span>
      <span className="lc-rf-autoevt-body">
        <span className="lc-rf-autoevt-label">{heading}</span>
        {body && body.toLowerCase() !== heading.toLowerCase() && <span className="lc-rf-autoevt-text">{body}</span>}
        {rules && rules.length > 0 && (
          <ul className="lc-rf-rulesevt-list" aria-label="Derived rules">
            {rules.map((r) => {
              const definition = ruleDefinition(r);
              return (
                <li key={r.id} className={r.sign === '-' ? 'is-neg' : 'is-pos'}>
                  <span className="lc-rf-rulesevt-sign" aria-label={r.sign === '-' ? 'Penalty' : 'Reward'}>
                    {r.sign === '-' ? '−' : '+'}
                  </span>
                  <span className="lc-rf-rulesevt-text">{r.description}</span>
                  <span className="lc-rf-mono-faint">×{formatWeight(r.weight)}</span>
                  {definition && <span className="lc-rf-rulesevt-def">{definition}</span>}
                </li>
              );
            })}
          </ul>
        )}
      </span>
      <Time at={at} />
    </div>
  );
});

/** `rebuilt` events (§14.2): "REBUILT & RESTARTED desk · 3 changed files: server.mjs, params.json". */
export const RebuiltEventRow = memo(function RebuiltEventRow({ at, text }: { at: number; text: string }) {
  const view = rebuiltEventView(text);
  return (
    <div className="lc-rf-autoevt lc-rf-rebuilt is-success" role="note" data-event="rebuilt" title={view.text || undefined}>
      <span className="lc-rf-autoevt-icon" aria-hidden="true">
        <Hammer size={12} />
      </span>
      <span className="lc-rf-autoevt-body">
        <span className="lc-rf-autoevt-label">Rebuilt &amp; restarted</span>
        {view.process && <span className="lc-rf-rebuilt-proc">{view.process}</span>}
        {view.fileCount !== null ? (
          <span className="lc-rf-autoevt-text lc-rf-rebuilt-files">{view.summary}</span>
        ) : (
          view.text && <span className="lc-rf-autoevt-text">{view.text}</span>
        )}
      </span>
      <Time at={at} />
    </div>
  );
});

const ITERATION_STATE_LABELS: Record<IterationRowState, string> = {
  running: 'Running',
  kept: 'Kept',
  reverted: 'Reverted',
  error: 'Error',
  interrupted: 'Interrupted',
  scored: 'Scored',
};

export const IterationCard = memo(function IterationCard({
  run,
  index,
  iteration,
  actions,
}: {
  run: ReinforceRun;
  index: number;
  iteration: ReinforceIteration;
  actions: RunChatActions;
}) {
  const [open, setOpen] = useState(false);
  const state = iterationRowState(run, iteration);
  const now = useNow(1000, state === 'running');
  const name = index === 0 ? 'Baseline' : `Iteration #${String(index).padStart(2, '0')}`;
  const plan =
    index === 0
      ? 'The untouched folder, scored before any change'
      : firstLine(iteration.plan) || (state === 'running' ? `${phaseLabel(iteration.phase)}…` : 'No plan recorded');
  const duration =
    iteration.endedAt !== null
      ? formatDuration(iterationDurationMs(iteration, iteration.endedAt))
      : state === 'running'
        ? formatDuration(iterationDurationMs(iteration, now))
        : '—';
  const delta = index > 0 ? iteration.delta : null;
  const roundedDelta = delta === null ? 0 : Math.round(delta * 10) / 10;
  const bodyId = `lc-rf-tcard-it-${run.id}-${index}`;
  const sessionTitle = `${run.title || 'Run'} · ${index === 0 ? 'Baseline' : `Iteration #${index}`}`;

  return (
    <article className={clsx('lc-rf-tcard lc-rf-itcard', `is-${state}`)} aria-label={name}>
      <header className="lc-rf-tcard-head">
        <span className="lc-rf-tcard-kicker">{name}</span>
        <span className={clsx('lc-rf-it-state', `is-${state}`)}>
          {state === 'running' ? (
            <>
              <MiniRing size={11} spinning />
              {phaseLabel(iteration.phase)}
            </>
          ) : index === 0 && state === 'scored' ? (
            'Baseline'
          ) : (
            ITERATION_STATE_LABELS[state]
          )}
        </span>
        <AuditMark audit={iteration.audit} />
        <span className="lc-rf-tcard-spacer" />
        <span className="lc-rf-tcard-time">{duration}</span>
      </header>
      <div className="lc-rf-tcard-main">
        <p className="lc-rf-tcard-plan" title={iteration.plan || undefined}>
          {plan}
        </p>
        <div className="lc-rf-tcard-score" aria-label={`Score ${formatScore(iteration.score?.total ?? null)}`}>
          <span className="lc-rf-tcard-score-value">{formatScore(iteration.score?.total ?? null)}</span>
          {delta !== null && (
            <span className={clsx('lc-rf-it-delta', roundedDelta > 0 && 'is-up', roundedDelta < 0 && 'is-down')}>
              {formatDelta(delta)}
            </span>
          )}
        </div>
      </div>
      {iteration.error && state !== 'running' && (
        <div className="lc-rf-callout is-error" role="alert">
          <TriangleAlert size={14} aria-hidden="true" />
          <span>{iteration.error}</span>
        </div>
      )}
      {state === 'running' && run.phaseDetail && <p className="lc-rf-tcard-detail">{run.phaseDetail}</p>}
      <footer className="lc-rf-tcard-actions">
        <button
          type="button"
          className="lc-rf-btn lc-rf-btn-sm lc-rf-btn-ghost"
          aria-expanded={open}
          aria-controls={bodyId}
          onClick={() => setOpen((v) => !v)}
        >
          <ChevronDown size={13} className={clsx('lc-rf-tcard-caret', open && 'is-open')} aria-hidden="true" />
          {open ? 'Hide details' : 'Details'}
        </button>
        {iteration.sessionId && (
          <button
            type="button"
            className="lc-rf-btn lc-rf-btn-sm"
            onClick={() =>
              actions.openSession({
                sessionId: iteration.sessionId!,
                title: sessionTitle,
                tab: state === 'running' ? 'browser' : 'transcript',
              })
            }
          >
            {state === 'running' ? <MonitorPlay size={12} aria-hidden="true" /> : <ScrollText size={12} aria-hidden="true" />}
            {state === 'running' ? 'Open live view' : 'Open transcript'}
          </button>
        )}
        {iteration.screenshots.length > 0 && (
          <span className="lc-rf-mono-faint">
            {iteration.screenshots.length} {iteration.screenshots.length === 1 ? 'screenshot' : 'screenshots'}
          </span>
        )}
        {iteration.commit && <span className="lc-rf-mono-faint lc-rf-tcard-commit">commit {shortCommit(iteration.commit)}</span>}
      </footer>
      {open && (
        <IterationDetails
          id={bodyId}
          run={run}
          it={iteration}
          onOpenTranscript={(it) => it.sessionId && actions.openSession({ sessionId: it.sessionId, title: sessionTitle, tab: 'transcript' })}
          onRestore={actions.requestRestore}
          onOpenImages={actions.openImages}
        />
      )}
    </article>
  );
});

export const PolicyCard = memo(function PolicyCard({
  run,
  version,
  status,
  text,
  policy,
  actions,
}: {
  run: ReinforceRun;
  version: number;
  status: LivePolicyStatus;
  text: string;
  policy: LivePolicyVersion | null;
  actions: RunChatActions;
}) {
  const busy = useLive((s) => s.busy[run.id]);
  const current = policy?.status ?? status;
  const action = policy ? versionAction(run, policy) : null;
  const delta = policy ? versionReplayDelta(policy) : null;
  const building = current === 'building';
  const sessionTitle = `${run.title || 'Run'} · policy v${version}`;

  return (
    <article className={clsx('lc-rf-tcard lc-rf-polcard', `is-${current}`)} aria-label={`Policy v${version}`}>
      <header className="lc-rf-tcard-head">
        <span className="lc-rf-tcard-kicker">Policy v{version}</span>
        <span className={clsx('lc-rf-pol-status', `is-${current}`)}>
          {building && <MiniRing size={11} spinning />}
          {VERSION_STATUS_LABELS[current] ?? current}
        </span>
        {run.live?.championVersion === version && current !== 'champion' && <span className="lc-rf-hud">Champion</span>}
        <span className="lc-rf-tcard-spacer" />
        {policy && <span className="lc-rf-tcard-time">{clockTime(policy.createdAt)}</span>}
      </header>
      <div className="lc-rf-tcard-main">
        <div className="lc-rf-tcard-text">
          <p className="lc-rf-tcard-plan">{policy?.approach || text || (building ? 'The builder is writing this policy…' : 'Approach not recorded')}</p>
          {policy?.summary && <p className="lc-rf-tcard-sub">{firstLine(policy.summary)}</p>}
          {Array.isArray(policy?.signalSummary) && policy.signalSummary.length > 0 && (
            <p className="lc-rf-tcard-sub lc-rf-tcard-signals" title="The named signals this version trades on, most important first">
              <span className="lc-rf-tcard-signals-label">Trades on</span>
              {policy.signalSummary.map((s, i) => (
                <span key={`${i}:${s.name}`} className="lc-rf-tcard-signal">
                  {s.name}
                  {typeof s.weight === 'number' && Number.isFinite(s.weight) && <small> ×{Math.round(s.weight * 100) / 100}</small>}
                </span>
              ))}
            </p>
          )}
        </div>
      </div>
      {policy && (policy.replayReward !== null || policy.shadowSteps > 0 || policy.liveSteps > 0) && (
        <dl className="lc-rf-pol-figures">
          {policy.replayReward !== null && (
            <div>
              <dt>Replay</dt>
              <dd>{formatLiveReward(policy.replayReward)}</dd>
            </div>
          )}
          {policy.baselineReplayReward !== null && (
            <div>
              <dt>Champion then</dt>
              <dd>
                {formatLiveReward(policy.baselineReplayReward)}
                {delta?.pct !== null && delta?.pct !== undefined && (
                  <span className={clsx('lc-rf-it-delta', delta.abs > 0 && 'is-up', delta.abs < 0 && 'is-down')}>
                    {formatPct(delta.pct)}
                  </span>
                )}
              </dd>
            </div>
          )}
          {policy.shadowSteps > 0 && (
            <div>
              <dt>Shadow</dt>
              <dd>
                {formatLiveReward(policy.shadowReward)} · {policy.shadowSteps} steps
              </dd>
            </div>
          )}
          {policy.liveSteps > 0 && (
            <div>
              <dt>Live</dt>
              <dd>
                {formatLiveReward(policy.liveReward)} · {policy.liveSteps} steps
              </dd>
            </div>
          )}
        </dl>
      )}
      {policy?.error && (
        <div className="lc-rf-callout is-error" role="alert">
          <TriangleAlert size={14} aria-hidden="true" />
          <span>{policy.error}</span>
        </div>
      )}
      <footer className="lc-rf-tcard-actions">
        {policy?.sessionId && (
          <button
            type="button"
            className="lc-rf-btn lc-rf-btn-sm"
            onClick={() =>
              actions.openSession({ sessionId: policy.sessionId!, title: sessionTitle, tab: building ? 'terminal' : 'transcript' })
            }
          >
            {building ? <MonitorPlay size={12} aria-hidden="true" /> : <ScrollText size={12} aria-hidden="true" />}
            {building ? 'Open live view' : 'Open transcript'}
          </button>
        )}
        {policy && action && (
          <button
            type="button"
            className="lc-rf-btn lc-rf-btn-sm"
            disabled={!!busy}
            onClick={() => actions.requestVersionAction(policy, action)}
          >
            {action === 'promote' ? 'Promote' : 'Roll back to this'}
            <span className="lc-rf-arrow" aria-hidden="true" />
          </button>
        )}
        {policy?.path && (
          <span className="lc-rf-mono-faint lc-rf-tcard-commit" title={policy.path}>
            {policy.path}
          </span>
        )}
      </footer>
    </article>
  );
});

export const LearningsBlock = memo(function LearningsBlock({ at, items }: { at: number; items: string[] }) {
  return (
    <section className="lc-rf-tlearn" aria-label="Learnings">
      <header className="lc-rf-tlearn-head">
        <Sparkles size={12} aria-hidden="true" />
        <span className="lc-rf-eyebrow">Learned</span>
        <Time at={at} />
      </header>
      <ul className="lc-rf-bullets">
        {items.map((lesson, i) => (
          <li key={`${i}:${lesson}`}>{lesson}</li>
        ))}
      </ul>
    </section>
  );
});

// ───────────────────────────── live activity & run state ─────────────────────────────

/** "Building iteration 5 — Running npm test…" with OPEN LIVE VIEW, while the run is running. */
export function ActivityRow({ run, actions }: { run: ReinforceRun; actions: RunChatActions }) {
  const sessionId = activityView(run, null)?.sessionId ?? null;
  const runtime = useApp((s) => (sessionId ? s.runtime[sessionId] : undefined));
  const request = useReinforce((s) => s.requests[run.id]);
  const liveData = useLive(selectLiveData(run.id));

  useEffect(() => {
    if (sessionId) socket.send({ type: 'subscribe', sessionId });
  }, [sessionId]);

  // §13.2: while a retry is scheduled the row counts down to the next attempt.
  const retryScheduled = run.status === 'running' && typeof run.autopilotState?.nextRetryAt === 'number';
  const now = useNow(1000, retryScheduled);
  const retry = retryScheduled ? pendingRetry(run, now) : null;

  const view = activityView(run, runtime);
  if (!view) return null;
  const live = runKind(run) === 'live';
  const metrics = liveData.metrics ?? run.live?.metrics ?? null;
  let title = view.title;
  let detail = view.detail;
  if (request?.action === 'stop') {
    title = 'Stopping';
    detail = 'Aborting the builder and stopping started processes…';
  } else if (retry) {
    const when = retry.msLeft <= 1000 ? 'retrying now' : `next attempt in ${formatCountdown(retry.msLeft)}`;
    const attempts = retry.failures > 0 ? ` · ${retry.failures} failed ${retry.failures === 1 ? 'attempt' : 'attempts'}` : '';
    detail = `${retry.reason ? `${retry.reason} — ` : ''}${when}${attempts}`;
  } else if (request?.action === 'pause') {
    detail = detail ? `${detail} · pauses after this phase` : 'Pauses after this phase';
  }
  if (!detail && live && run.phase === 'live' && metrics) detail = liveMetricsLine(metrics);

  return (
    <div className={clsx('lc-rf-activity', view.waiting && 'is-waiting', retry && 'is-retrying')} role="status" aria-live="polite">
      <span className="lc-rf-activity-ring" aria-hidden="true">
        <MiniRing size={16} spinning={!view.waiting} />
      </span>
      <span className="lc-rf-activity-text">
        <span className="lc-rf-activity-title">{title}</span>
        {detail && <span className="lc-rf-activity-detail">{detail}</span>}
      </span>
      {view.sessionId && (
        <button
          type="button"
          className="lc-rf-btn lc-rf-btn-sm"
          onClick={() =>
            actions.openSession({
              sessionId: view.sessionId!,
              title: `${run.title || 'Run'} · ${view.label}`,
              tab: live ? 'terminal' : 'browser',
            })
          }
        >
          <MonitorPlay size={12} aria-hidden="true" />
          Open live view
          <span className="lc-rf-arrow" aria-hidden="true" />
        </button>
      )}
    </div>
  );
}

/** Closing row of a run that isn't running: draft checklist, paused, or finished with START AGAIN. */
export function RunStateRow({ run }: { run: ReinforceRun }) {
  const busy = useReinforce((s) => s.busy[run.id]);
  const saveError = useReinforce((s) => s.saveErrors[run.id]);
  const store = useReinforce.getState;

  if (run.status === 'running') return null;

  if (run.status === 'draft') {
    // §14.1: rules are optional — say so instead of blocking START.
    const rulesHint = draftRulesHint(run.config);
    return (
      <section className="lc-rf-staterow is-draft" aria-label="Draft run">
        <div className="lc-rf-staterow-text">
          <span className="lc-rf-eyebrow">Draft · not started</span>
          <p>Review the proposed settings, tell the coordinator what to change, then start the run.</p>
          {rulesHint && (
            <p className="lc-rf-hint" data-testid="draft-rules-hint">
              {rulesHint}
            </p>
          )}
          {saveError && <p className="lc-rf-field-error">{saveError}</p>}
        </div>
        <div className="lc-rf-row">
          <button type="button" className="lc-rf-btn lc-rf-btn-sm" onClick={() => store().openPanel('settings')}>
            <Settings2 size={12} aria-hidden="true" />
            Review settings
          </button>
          <button
            type="button"
            className="lc-rf-btn lc-rf-btn-sm lc-rf-btn-primary"
            disabled={!!busy}
            onClick={() => void store().startDraft(run.id)}
          >
            {busy === 'start' || busy === 'update' ? (
              <LoaderCircle size={12} className="lc-spin" aria-hidden="true" />
            ) : (
              <Play size={12} aria-hidden="true" />
            )}
            Start
            <span className="lc-rf-arrow" aria-hidden="true" />
          </button>
        </div>
      </section>
    );
  }

  if (run.status === 'paused') {
    return (
      <section className="lc-rf-staterow is-paused" aria-label="Paused">
        <div className="lc-rf-staterow-text">
          <span className="lc-rf-eyebrow is-warning">Paused</span>
          <p>{run.phaseDetail || 'State is saved. Messages you send now are used when it resumes.'}</p>
        </div>
        <button
          type="button"
          className="lc-rf-btn lc-rf-btn-sm lc-rf-btn-primary"
          disabled={!!busy}
          onClick={() => void store().runAction(run.id, 'resume')}
        >
          <Play size={12} aria-hidden="true" />
          Resume
          <span className="lc-rf-arrow" aria-hidden="true" />
        </button>
      </section>
    );
  }

  return (
    <section className={clsx('lc-rf-staterow', `is-${run.status}`)} aria-label={statusLabel(run.status)}>
      <div className="lc-rf-staterow-text">
        <span className={clsx('lc-rf-eyebrow', run.status === 'failed' && 'is-danger')}>{statusLabel(run.status)}</span>
        {run.stopReason && <p>{run.stopReason}</p>}
        <p className="lc-rf-hint">Tell it what to add or change, then start again to continue from the best version.</p>
      </div>
      <button
        type="button"
        className="lc-rf-btn lc-rf-btn-sm"
        disabled={!!busy}
        onClick={() => void store().runAction(run.id, 'start')}
      >
        <RotateCcw size={12} aria-hidden="true" />
        Start again
        <span className="lc-rf-arrow" aria-hidden="true" />
      </button>
    </section>
  );
}
