import { useEffect, useMemo } from 'react';
import { clsx } from 'clsx';
import type { ReinforceRun } from '../../../../shared/protocol';
import type { LiveRunState } from '../../../../shared/reinforce';
import { selectLiveData, useLive } from '../../../state/liveStore';
import { useReinforce } from '../../../state/reinforceStore';
import { useNow } from '../hooks';
import { FEED_STATUS_LABELS, formatAgo, formatCompact, formatRate, formatReward } from '../live/liveLogic';
import { REBASELINED_TEXT, rewardAuditView, type AuditTone } from '../live/rulesLogic';
import { runKind } from '../reinforceLogic';
import { autopilotStrip } from './autopilotLogic';
import { environmentSummary, type EnvTone } from './environmentLogic';
import { goalMetrics, sparkline } from './threadLogic';

const EMPTY_SERIES: LiveRunState['rewardSeries'] = [];
const SPARK_W = 112;
const SPARK_H = 24;

function Metric({
  label,
  value,
  suffix,
  sub,
  tone,
  subTone,
}: {
  label: string;
  value: string;
  suffix?: string;
  sub?: string;
  tone?: 'up' | 'down' | 'reached' | 'warning' | 'danger' | null;
  subTone?: 'up' | 'down' | null;
}) {
  return (
    <span className="lc-rf-metric">
      <span className="lc-rf-metric-label">{label}</span>
      <span className="lc-rf-metric-row">
        <span className={clsx('lc-rf-metric-value', tone && `is-${tone}`)}>
          {value}
          {suffix && <small>{suffix}</small>}
        </span>
        {sub && <span className={clsx('lc-rf-metric-sub', subTone && `is-${subTone}`)}>{sub}</span>}
      </span>
    </span>
  );
}

/**
 * Compact metrics under the run top bar; clicking opens the DASHBOARD tab. Runs with a managed environment also show
 * its status ("DESK ● READY"), which opens the CONSOLES tab, and every run shows its autopilot state ("RETRY IN 2:40",
 * "SELF-HEALED 3M AGO", §13.2), which opens SETTINGS.
 */
export function RunMetricsStrip({ run }: { run: ReinforceRun }) {
  const open = () => useReinforce.getState().openPanel('dashboard');
  return (
    <div className="lc-rf-metrics-bar">
      {runKind(run) === 'live' ? <LiveStrip run={run} onOpen={open} /> : <GoalStrip run={run} onOpen={open} />}
      {runKind(run) === 'live' && <AuditMetric run={run} onOpen={open} />}
      <AutopilotMetric run={run} />
      <EnvironmentMetric run={run} />
    </div>
  );
}

const ENV_TONE_CLASS: Record<EnvTone, string | null> = { success: 'is-up', warning: 'is-warning', danger: 'is-danger', default: null };

const AUDIT_TONE_CLASS: Record<AuditTone, string | null> = { success: 'is-up', danger: 'is-danger', default: null };

function truncateNote(text: string, max: number): string {
  const line = text.replace(/\s+/g, ' ').trim();
  return line.length <= max ? line : `${line.slice(0, max - 1).trimEnd()}…`;
}

/** "REWARD AUDIT · ALIGNED" — the last reward-alignment verdict (§14.1); opens the DASHBOARD (rules section). */
function AuditMetric({ run, onOpen }: { run: ReinforceRun; onOpen: () => void }) {
  const view = useMemo(() => rewardAuditView(run.live?.rewardAudit ?? null), [run.live?.rewardAudit]);
  if (!view) return null;
  const sub = view.rebaselined ? REBASELINED_TEXT : view.note ? truncateNote(view.note, 48) : null;
  return (
    <button
      type="button"
      className={clsx('lc-rf-metrics-env lc-rf-metrics-audit', `is-${view.tone}`)}
      onClick={onOpen}
      title={`${view.title} — open the dashboard`}
      aria-label={`Reward audit: ${view.verdict.toLowerCase()}${sub ? `, ${sub}` : ''}. Open the dashboard`}
      data-testid="reward-audit-metric"
    >
      <span className="lc-rf-metric">
        <span className="lc-rf-metric-label">Reward audit</span>
        <span className="lc-rf-metric-row">
          <span className={clsx('lc-rf-metric-value is-hud', AUDIT_TONE_CLASS[view.tone])}>{view.verdict}</span>
          {sub && <span className="lc-rf-metric-sub lc-rf-env-sub">{sub}</span>}
        </span>
      </span>
      <span className="lc-rf-metrics-open" aria-hidden="true">
        Dashboard
        <span className="lc-rf-arrow" />
      </span>
    </button>
  );
}

/** "AUTOPILOT · RETRY IN 2:40" — the run's autopilot state; opens SETTINGS (where the toggle lives). */
function AutopilotMetric({ run }: { run: ReinforceRun }) {
  const retryPending = run.status === 'running' && typeof run.autopilotState?.nextRetryAt === 'number';
  const recent = !!run.autopilotState?.lastSelfHealAt || !!run.autopilotState?.resumedOnBootAt;
  const now = useNow(retryPending ? 1000 : 30_000, retryPending || (recent && run.status === 'running'));
  const view = autopilotStrip(run, now);
  return (
    <button
      type="button"
      className={clsx('lc-rf-metrics-env lc-rf-metrics-auto', `is-${view.state}`)}
      onClick={() => useReinforce.getState().openPanel('settings')}
      title={`${view.title} — open settings`}
      aria-label={`Autopilot: ${view.value}${view.sub ? `, ${view.sub}` : ''}. Open settings`}
      data-testid="autopilot-metric"
    >
      <span className="lc-rf-metric">
        <span className="lc-rf-metric-label">Autopilot</span>
        <span className="lc-rf-metric-row">
          <span className={clsx('lc-rf-metric-value is-hud', view.tone && `is-${view.tone}`)}>{view.value}</span>
          {view.sub && <span className="lc-rf-metric-sub lc-rf-env-sub">{view.sub}</span>}
        </span>
      </span>
      <span className="lc-rf-metrics-open" aria-hidden="true">
        Settings
        <span className="lc-rf-arrow" />
      </span>
    </button>
  );
}

function EnvironmentMetric({ run }: { run: ReinforceRun }) {
  const summary = useMemo(() => environmentSummary(run.config.environment, run.environment), [run.config.environment, run.environment]);
  if (!summary) return null;
  return (
    <button
      type="button"
      className={clsx('lc-rf-metrics-env', `is-${summary.tone}`)}
      onClick={() => useReinforce.getState().openPanel('consoles')}
      title={`${summary.text}${summary.sub ? ` · ${summary.sub}` : ''} — open consoles`}
      aria-label={`Environment: ${summary.text}. Open consoles`}
    >
      <span className="lc-rf-metric">
        <span className="lc-rf-metric-label">{summary.label}</span>
        <span className="lc-rf-metric-row">
          <span className={clsx('lc-rf-metric-value lc-rf-env-value', ENV_TONE_CLASS[summary.tone])}>
            <span className={clsx('lc-rf-env-dot', `is-${summary.tone}`)} aria-hidden="true" />
            {summary.value}
          </span>
          {summary.sub && <span className="lc-rf-metric-sub lc-rf-env-sub">{summary.sub}</span>}
        </span>
      </span>
      <span className="lc-rf-metrics-open" aria-hidden="true">
        Consoles
        <span className="lc-rf-arrow" />
      </span>
    </button>
  );
}

function OpenHint() {
  return (
    <span className="lc-rf-metrics-open" aria-hidden="true">
      Dashboard
      <span className="lc-rf-arrow" />
    </span>
  );
}

function GoalStrip({ run, onOpen }: { run: ReinforceRun; onOpen: () => void }) {
  const m = goalMetrics(run);
  return (
    <button type="button" className="lc-rf-metrics" onClick={onOpen} title="Open the dashboard">
      <Metric label="Best score" value={m.best} sub={m.bestSub} tone={m.reached ? 'reached' : null} />
      <Metric label="Last score" value={m.last} sub={m.lastDelta || undefined} subTone={m.lastTone} />
      <Metric label="Iteration" value={String(m.iteration)} suffix={`/${m.maxIterations}`} />
      <Metric label="Target" value={m.target} sub={m.reached ? 'reached' : undefined} tone={m.reached ? 'reached' : null} />
      <OpenHint />
    </button>
  );
}

function LiveStrip({ run, onOpen }: { run: ReinforceRun; onOpen: () => void }) {
  useEffect(() => {
    useLive.getState().init();
  }, []);
  useEffect(() => {
    useLive.getState().ingestRun(run);
  }, [run]);

  const selector = useMemo(() => selectLiveData(run.id), [run.id]);
  const data = useLive(selector);
  const now = useNow(1000, run.status === 'running');
  const metrics = data.metrics ?? run.live?.metrics ?? null;
  const series = data.series.length > 0 ? data.series : (run.live?.rewardSeries ?? EMPTY_SERIES);
  const spark = useMemo(() => sparkline(series.slice(-400).map((p) => p.rolling), SPARK_W, SPARK_H), [series]);
  const rolling = metrics?.rollingReward ?? null;
  const champion = run.live?.championVersion ?? null;
  const versions = run.live?.versions.length ?? 0;
  const feed = metrics?.feedStatus ?? 'idle';

  return (
    <button type="button" className="lc-rf-metrics is-live" onClick={onOpen} title="Open the dashboard">
      <span className="lc-rf-metric is-spark">
        <span className="lc-rf-metric-label">Rolling reward</span>
        <span className="lc-rf-metric-row">
          <span className={clsx('lc-rf-metric-value', rolling !== null && rolling > 0 && 'is-up', rolling !== null && rolling < 0 && 'is-down')}>
            {formatReward(rolling)}
          </span>
          <svg className="lc-rf-spark" width={SPARK_W} height={SPARK_H} viewBox={`0 0 ${SPARK_W} ${SPARK_H}`} aria-hidden="true">
            {spark.zeroY !== null && <line x1={0} x2={SPARK_W} y1={spark.zeroY} y2={spark.zeroY} className="is-zero" />}
            {spark.path && <path d={spark.path} />}
          </svg>
        </span>
      </span>
      <Metric label="Steps" value={formatCompact(metrics?.steps ?? 0)} />
      <Metric label="+ rate" value={formatRate(metrics?.positiveRate ?? null)} />
      <Metric
        label="Champion"
        value={champion !== null ? `v${champion}` : '—'}
        sub={`${versions} ${versions === 1 ? 'version' : 'versions'}`}
      />
      <Metric
        label="Feed"
        value={FEED_STATUS_LABELS[feed] ?? feed}
        sub={metrics?.lastObservationAt ? formatAgo(metrics.lastObservationAt, now) : 'no data yet'}
        tone={feed === 'error' ? 'danger' : feed === 'stalled' ? 'warning' : feed === 'running' ? 'up' : null}
      />
      <OpenHint />
    </button>
  );
}
