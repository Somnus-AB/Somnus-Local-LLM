import '../../../styles/reinforce-live.css';
import { useEffect, useState } from 'react';
import { clsx } from 'clsx';
import { GitBranch, OctagonX, Pause, Pencil, Play, Square, Trash2 } from 'lucide-react';
import type { ReinforceRun } from '../../../../shared/protocol';
import type { LiveConfig, LiveStep } from '../../../../shared/reinforce';
import type { ReinforceRunAction } from '../../../api/reinforceApi';
import { socket } from '../../../api/ws';
import { basename } from '../../../lib/format';
import { selectLiveData, useLive } from '../../../state/liveStore';
import { useReinforce, type RunRequest } from '../../../state/reinforceStore';
import { useApp } from '../../../state/store';
import { PermissionPrompt } from '../../conversation/PermissionPrompt';
import { QuestionPrompt } from '../../conversation/QuestionPrompt';
import { useNow } from '../hooks';
import { runControls } from '../reinforceLogic';
import { BaseCard } from './BaseCard';
import { hasBaseContent } from './baseLogic';
import { DataSourcesCard } from './DataSourcesCard';
import { LearningCyclePanel } from './LearningCyclePanel';
import { Callout, FeedStatusChip, Hud, LiveConfirm, RunStatusChip } from './liveParts';
import {
  POLICY_KIND_INFO,
  REWARD_MODE_INFO,
  activeBuilder,
  describeFeed,
  FEED_KIND_INFO,
  findVersion,
  formatAgo,
  formatCompact,
  formatRate,
  formatReward,
  formatSeconds,
  livePhaseLabel,
  needsRewardApproval,
  type RewardPoint,
} from './liveLogic';
import { PolicyVersions } from './PolicyVersions';
import { RewardChart } from './RewardChart';
import { RewardReviewModal } from './RewardReviewModal';
import { RewardRulesPanel } from './RewardRulesPanel';
import { StepStream } from './StepStream';
import { TranscriptModal, type TranscriptTarget } from './TranscriptModal';

export interface LiveDashboardProps {
  run: ReinforceRun;
  /**
   * Inside another surface (the run chat's DASHBOARD tab, §10.1): no page header, run controls, builder prompts or
   * configuration card — the host shows those — and a layout that fits a narrow panel.
   */
  embedded?: boolean;
}

/** After Stop, the run should end within this time; afterwards FORCE STOP is emphasized. */
const STOP_GRACE_MS = 3000;
const EMPTY_STEPS: LiveStep[] = [];
const EMPTY_SERIES: RewardPoint[] = [];

/**
 * LIVE run dashboard (SPEC-PHASE3.md §9.1): KPI strip, live reward chart, step stream, policy versions, reward rules
 * with REVIEW & APPROVE, learning cycle with LEARN NOW, learnings and PAUSE / RESUME / STOP / FORCE STOP.
 */
export default function LiveDashboard({ run, embedded = false }: LiveDashboardProps) {
  useEffect(() => {
    useLive.getState().init();
  }, []);
  useEffect(() => {
    useLive.getState().ingestRun(run);
  }, [run]);

  const data = useLive(selectLiveData(run.id));
  const request = useReinforce((s) => s.requests[run.id]);
  const [transcript, setTranscript] = useState<TranscriptTarget | null>(null);
  const [reviewOpen, setReviewOpen] = useState(false);

  const cfg = run.config.live ?? null;
  const live = run.live ?? null;
  const running = run.status === 'running';
  const metrics = data.metrics ?? live?.metrics ?? null;
  const steps = data.steps.length > 0 ? data.steps : (live?.recentSteps ?? EMPTY_STEPS);
  const series = data.series.length > 0 ? data.series : (live?.rewardSeries ?? EMPTY_SERIES);
  const now = useNow(1000, running || !!request);
  const stopOverdue = !embedded && request?.action === 'stop' && now - request.at > STOP_GRACE_MS;
  const builder = embedded ? null : activeBuilder(run);
  const champion = live ? findVersion(run, live.championVersion) : null;
  const approval = needsRewardApproval(run);

  if (!cfg) {
    return (
      <div className={clsx('lc-rl lc-rl-dash lc-rl-dash-state', embedded && 'is-embedded')}>
        <span className="lc-eyebrow">Not a live run</span>
        <p>This run has no live configuration.</p>
        {!embedded && (
          <button type="button" className="lc-btn lc-btn-mono" onClick={() => useReinforce.getState().showHome()}>
            All runs
          </button>
        )}
      </div>
    );
  }

  const feedStatus = metrics?.feedStatus ?? 'idle';
  const showStopReason = !!run.stopReason && !running;
  const hasCallouts =
    run.status === 'draft' || showStopReason || stopOverdue || approval || feedStatus === 'error' || cfg.actionMode === 'live';

  return (
    <div className={clsx('lc-rl lc-rl-dash', embedded && 'is-embedded')}>
      {!embedded && <DashboardHeader run={run} cfg={cfg} request={request ?? null} stopOverdue={stopOverdue} />}

      <div className="lc-rl-dash-body">
        {hasBaseContent(cfg, live) && <BaseCard run={run} cfg={cfg} now={now} />}

        {hasCallouts && (
          <div className="lc-rl-callouts">
            {run.status === 'draft' && (
              <Callout tone="info" title="Draft">
                Start the run to set up the workspace: the builder writes the reward function, its tests and a V1 baseline
                policy, then the feed starts.
              </Callout>
            )}
            {showStopReason && (
              <Callout tone={run.status === 'failed' ? 'error' : run.status === 'completed' ? 'success' : 'info'} title={run.status}>
                {run.stopReason}
              </Callout>
            )}
            {stopOverdue && (
              <Callout tone="warning" title="Still stopping">
                The run hasn&apos;t finished stopping yet. Use Force stop to end it immediately.
              </Callout>
            )}
            {approval && (
              <Callout
                tone="warning"
                title="Your approval is needed"
                action={
                  <button type="button" className="lc-btn lc-btn-primary lc-btn-mono lc-arrow" onClick={() => setReviewOpen(true)}>
                    Review &amp; approve
                  </button>
                }
              >
                The builder generated the reward function. Review the code and its tests before the policy starts acting.
              </Callout>
            )}
            {feedStatus === 'error' && (
              <Callout tone="error" title="Feed error — retrying">
                {metrics?.feedError ?? 'The data source failed.'}
              </Callout>
            )}
            {cfg.actionMode === 'live' && (
              <Callout tone="danger" title="Live actions">
                The champion policy may place orders, send messages or change systems. You are responsible for what it
                does. Challengers always run in shadow.
              </Callout>
            )}
          </div>
        )}

        {builder && (
          <LiveChildPrompts
            sessionId={builder.sessionId}
            label={builder.version <= 1 && run.phase === 'setup' ? 'Setup builder' : `V${builder.version} builder`}
            onOpen={() => setTranscript({ sessionId: builder.sessionId, title: `V${builder.version} · builder transcript` })}
          />
        )}

        <div className="lc-rl-kpis" role="list" aria-label="Key figures">
          <Kpi label="Steps" value={metrics ? formatCompact(metrics.steps) : '—'} sub={`mean ${formatReward(metrics?.meanReward ?? null)} / step`} />
          <Kpi label="Total reward" value={formatReward(metrics?.totalReward ?? null)} tone={toneOf(metrics?.totalReward ?? null)} sub="since start" />
          <Kpi label="Rolling reward" value={formatReward(metrics?.rollingReward ?? null)} tone={toneOf(metrics?.rollingReward ?? null)} sub="last 100 rewarded" hero />
          <Kpi label="+ rate" value={formatRate(metrics?.positiveRate ?? null)} sub="of rewarded steps" />
          <div className="lc-rl-kpi" role="listitem">
            <span className="lc-rl-kpi-label">Feed</span>
            <span className="lc-rl-kpi-value is-chip">
              <FeedStatusChip status={feedStatus} />
            </span>
            <span className="lc-rl-kpi-sub" title={FEED_KIND_INFO[cfg.feed.kind].label}>
              last observation {formatAgo(metrics?.lastObservationAt ?? null, now)}
            </span>
          </div>
          <Kpi
            label="Champion"
            value={live?.championVersion !== null && live?.championVersion !== undefined ? `V${live.championVersion}` : '—'}
            sub={champion?.approach || (live?.challengerVersion ? `challenger V${live.challengerVersion}` : 'no champion yet')}
          />
        </div>

        <div className="lc-rl-dash-grid">
          <div className="lc-rl-dash-main">
            <RewardChart series={series} steps={steps} running={running} championVersion={live?.championVersion ?? null} />
            <StepStream run={run} steps={steps} totalSteps={metrics?.steps ?? null} />
            <PolicyVersions run={run} onOpenTranscript={setTranscript} />
          </div>
          <aside className="lc-rl-dash-side" aria-label="Learning and rules">
            <LearningCyclePanel run={run} now={now} />
            {((cfg.dataSources?.length ?? 0) > 0 || (live?.dataSourceStates?.length ?? 0) > 0) && <DataSourcesCard cfg={cfg} live={live} now={now} />}
            <RewardRulesPanel run={run} onReview={() => setReviewOpen(true)} />
            <section className="lc-rl-card" aria-label="Learnings">
              <header className="lc-rl-card-head">
                <div className="lc-rl-card-titles">
                  <span className="lc-eyebrow">Learnings</span>
                  <span className="lc-rl-mono-faint">{run.learnings.length}</span>
                </div>
              </header>
              {run.learnings.length === 0 ? (
                <p className="lc-rl-hint lc-rl-pad">Lessons from each improvement cycle appear here and carry into future runs.</p>
              ) : (
                <ul className="lc-rl-learnings">
                  {run.learnings.map((l, i) => (
                    <li key={i}>{l}</li>
                  ))}
                </ul>
              )}
            </section>
            {!embedded && <ConfigurationCard run={run} cfg={cfg} />}
          </aside>
        </div>
      </div>

      <TranscriptModal target={transcript} onClose={() => setTranscript(null)} />
      <RewardReviewModal
        run={run}
        open={reviewOpen}
        onClose={() => setReviewOpen(false)}
        onOpenTranscript={(target) => {
          setReviewOpen(false);
          setTranscript(target);
        }}
      />
    </div>
  );
}

/** Page header of the standalone dashboard: breadcrumb, inline rename, meta chips and the run controls. */
function DashboardHeader({
  run,
  cfg,
  request,
  stopOverdue,
}: {
  run: ReinforceRun;
  cfg: LiveConfig;
  request: RunRequest | null;
  stopOverdue: boolean;
}) {
  const busy = useReinforce((s) => s.busy[run.id]);
  const [confirmDelete, setConfirmDelete] = useState(false);
  const [renaming, setRenaming] = useState(false);
  const [titleDraft, setTitleDraft] = useState('');
  const running = run.status === 'running';
  const controls = runControls(run.status);

  const act = (action: ReinforceRunAction) => void useReinforce.getState().runAction(run.id, action);

  const commitRename = async (commit: boolean) => {
    if (!renaming) return;
    setRenaming(false);
    const next = titleDraft.replace(/\s+/g, ' ').trim().slice(0, 200);
    if (commit && next && next !== run.title) await useReinforce.getState().updateRun(run.id, { title: next });
  };

  return (
    <header className="lc-rl-dash-head">
      <div className="lc-rl-dash-titles">
        <nav className="lc-rl-crumbs" aria-label="Breadcrumb">
          <button type="button" className="lc-rl-link" onClick={() => useReinforce.getState().showHome()}>
            Reinforce
          </button>
          <span aria-hidden="true">/</span>
          <span>Live</span>
          <span aria-hidden="true">/</span>
          <span className="lc-rl-mono-faint">{run.id.slice(0, 8)}</span>
        </nav>
        {renaming ? (
          <input
            className="lc-input lc-rl-title-input"
            autoFocus
            value={titleDraft}
            maxLength={200}
            aria-label="Run title"
            onChange={(e) => setTitleDraft(e.target.value)}
            onFocus={(e) => e.currentTarget.select()}
            onBlur={() => void commitRename(true)}
            onKeyDown={(e) => {
              if (e.key === 'Enter') {
                e.preventDefault();
                void commitRename(true);
              } else if (e.key === 'Escape') {
                e.preventDefault();
                e.stopPropagation();
                void commitRename(false);
              }
            }}
          />
        ) : (
          <div className="lc-rl-title-row">
            <h1 className="lc-display lc-rl-dash-title" title={run.title}>
              {run.title || 'Untitled live run'}
            </h1>
            <button
              type="button"
              className="lc-icon-btn"
              onClick={() => {
                setTitleDraft(run.title);
                setRenaming(true);
              }}
              aria-label="Rename run"
              title="Rename"
            >
              <Pencil size={13} aria-hidden="true" />
            </button>
          </div>
        )}
        <p className="lc-rl-dash-objective" title={cfg.objective}>
          Learn how to {cfg.objective.replace(/^learn (how )?to\s+/i, '')}
        </p>
        <div className="lc-rl-dash-meta">
          <RunStatusChip status={run.status} />
          {running && <Hud>{livePhaseLabel(run.phase)}</Hud>}
          <Hud
            tone={cfg.actionMode === 'live' ? 'danger' : undefined}
            title={cfg.actionMode === 'live' ? 'The champion may cause real side effects' : 'Actions are only logged and scored'}
          >
            {cfg.actionMode === 'live' ? 'Live actions' : 'Shadow'}
          </Hud>
          {run.config.yolo && (
            <Hud tone="warning" title="Builder sessions auto-approve every action">
              YOLO
            </Hud>
          )}
          <Hud>{cfg.runtime}</Hud>
          <Hud title={run.config.workspace}>{basename(run.config.workspace)}</Hud>
          {run.branch && (
            <Hud title="Git branch of this run">
              <GitBranch size={11} aria-hidden="true" />
              {run.branch}
            </Hud>
          )}
        </div>
      </div>

      <div className="lc-rl-dash-controls">
        {controls.start && (
          <button type="button" className="lc-btn lc-btn-primary lc-btn-mono lc-arrow" disabled={!!busy} onClick={() => act('start')}>
            Start
          </button>
        )}
        {controls.pause && (
          <button
            type="button"
            className="lc-btn lc-btn-mono"
            disabled={!!busy || !!request}
            onClick={() => act('pause')}
            title="Stop the feed after the current step and keep all state"
          >
            <Pause size={12} aria-hidden="true" />
            {request?.action === 'pause' ? 'Pausing…' : 'Pause'}
          </button>
        )}
        {controls.resume && (
          <button type="button" className="lc-btn lc-btn-primary lc-btn-mono" disabled={!!busy} onClick={() => act('resume')}>
            <Play size={12} aria-hidden="true" />
            Resume
          </button>
        )}
        {controls.stop && (
          <button
            type="button"
            className="lc-btn lc-btn-mono"
            disabled={!!busy || request?.action === 'stop'}
            onClick={() => act('stop')}
            title="Stop the feed, the policy runners and any builder session"
          >
            <Square size={11} aria-hidden="true" />
            {request?.action === 'stop' ? 'Stopping…' : 'Stop'}
          </button>
        )}
        {controls.forceStop && (
          <button
            type="button"
            className={clsx('lc-btn lc-btn-danger lc-btn-mono', stopOverdue && 'is-urgent')}
            disabled={busy === 'force-stop'}
            onClick={() => act('force-stop')}
            title="End the run immediately and kill the processes it started"
          >
            <OctagonX size={12} aria-hidden="true" />
            Force stop
          </button>
        )}
        {controls.remove && (
          <button
            type="button"
            className="lc-icon-btn"
            disabled={!!busy}
            onClick={() => setConfirmDelete(true)}
            aria-label="Delete run"
            title="Delete run"
          >
            <Trash2 size={15} aria-hidden="true" />
          </button>
        )}
      </div>

      <LiveConfirm
        open={confirmDelete}
        title="Delete live run?"
        confirmLabel="Delete"
        danger
        onCancel={() => setConfirmDelete(false)}
        onConfirm={async () => {
          setConfirmDelete(false);
          await useReinforce.getState().deleteRun(run.id);
        }}
      >
        <strong>{run.title || 'Untitled live run'}</strong> and its history in Somnus AI DevTool are deleted. Files in the
        workspace (policies, steps, reward code) stay on disk.
      </LiveConfirm>
    </header>
  );
}

/** The run's mission (what the policy must always do), read-only: collapsed to three lines with SHOW MORE. */
function ConfigurationCard({ run, cfg }: { run: ReinforceRun; cfg: LiveConfig }) {
  return (
    <section className="lc-rl-card" aria-label="Configuration">
      <header className="lc-rl-card-head">
        <span className="lc-eyebrow">Configuration</span>
      </header>
      <dl className="lc-rl-facts">
        <div>
          <dt>Feed</dt>
          <dd title={describeFeed(cfg.feed)}>
            {FEED_KIND_INFO[cfg.feed.kind].label} · {describeFeed(cfg.feed)}
          </dd>
        </div>
        <div>
          <dt>Interval</dt>
          <dd>{formatSeconds(cfg.intervalSeconds)}</dd>
        </div>
        <div>
          <dt>Reward</dt>
          <dd>
            {REWARD_MODE_INFO[cfg.rewardMode].label} · delay {cfg.rewardDelaySteps}
          </dd>
        </div>
        <div>
          <dt>Policy</dt>
          <dd>
            {POLICY_KIND_INFO[cfg.policyKind].label}
            {cfg.policyModel ? ` · ${cfg.policyModel}` : ''} · ≤ {cfg.decisionTimeoutSeconds} s
          </dd>
        </div>
        <div>
          <dt>Evaluation</dt>
          <dd>{cfg.evaluationWindow} observations · 80/20</dd>
        </div>
        <div>
          <dt>Builder</dt>
          <dd>
            {run.config.builderModel || '—'}
            {run.config.judgeModel ? ` · judge ${run.config.judgeModel}` : ''}
          </dd>
        </div>
        <div>
          <dt>Budget</dt>
          <dd>
            {run.config.maxMinutes ? `${run.config.maxMinutes} min` : 'No time limit'} · {run.config.stepsPerIteration} steps / cycle
          </dd>
        </div>
        <div>
          <dt>Paper</dt>
          <dd>
            {typeof cfg.budgetCash === 'number' ? `$${cfg.budgetCash}` : 'Environment default'} ·{' '}
            {cfg.resetBudgetOnNewChampion !== false ? 'reset when a new version takes over' : 'no automatic reset'}
          </dd>
        </div>
        {(cfg.episodeSeconds != null || cfg.maxEntriesPerEpisode != null) && (
          <div>
            <dt>Rounds</dt>
            <dd>
              {cfg.episodeSeconds != null ? formatSeconds(cfg.episodeSeconds) : 'No round length'}
              {cfg.maxEntriesPerEpisode != null ? ` · ≤ ${cfg.maxEntriesPerEpisode} ${cfg.maxEntriesPerEpisode === 1 ? 'entry' : 'entries'}` : ''}
            </dd>
          </div>
        )}
      </dl>
    </section>
  );
}

function toneOf(value: number | null): 'pos' | 'neg' | undefined {
  if (value === null || !Number.isFinite(value) || value === 0) return undefined;
  return value > 0 ? 'pos' : 'neg';
}

function Kpi({ label, value, sub, tone, hero }: { label: string; value: string; sub?: string; tone?: 'pos' | 'neg'; hero?: boolean }) {
  return (
    <div className={clsx('lc-rl-kpi', hero && 'is-hero')} role="listitem">
      <span className="lc-rl-kpi-label">{label}</span>
      <span className={clsx('lc-rl-kpi-value', tone && `is-${tone}`)}>{value}</span>
      {sub && (
        <span className="lc-rl-kpi-sub" title={sub}>
          {sub}
        </span>
      )}
    </div>
  );
}

/** Pending permission request / question of the active builder session (non-YOLO runs), answered inline. */
function LiveChildPrompts({ sessionId, label, onOpen }: { sessionId: string; label: string; onOpen: () => void }) {
  const permission = useApp((s) => s.runtime[sessionId]?.pendingPermission ?? null);
  const question = useApp((s) => s.runtime[sessionId]?.pendingQuestion ?? null);

  // A session_state snapshot makes a request that is already pending (e.g. after a reload) show up.
  useEffect(() => {
    socket.send({ type: 'subscribe', sessionId });
  }, [sessionId]);

  if (!permission && !question) return null;
  return (
    <section className="lc-rl-approval" aria-label={permission ? 'Approval needed' : 'The builder has a question'}>
      <div className="lc-rl-row lc-rl-row-between">
        <span className="lc-eyebrow lc-rl-warn-text">{permission ? 'Approval needed' : 'Question from the builder'}</span>
        <div className="lc-rl-row">
          <Hud>{label}</Hud>
          <button type="button" className="lc-btn lc-btn-mono lc-rl-btn-sm" onClick={onOpen}>
            Transcript
          </button>
        </div>
      </div>
      {permission ? (
        <PermissionPrompt
          key={permission.requestId}
          request={permission}
          onRespond={(decision, feedback) => useReinforce.getState().respondPermission(permission, decision, feedback)}
        />
      ) : question ? (
        <QuestionPrompt
          key={question.requestId}
          request={question}
          onRespond={(answer) => useReinforce.getState().respondQuestion(question, answer)}
        />
      ) : null}
    </section>
  );
}
