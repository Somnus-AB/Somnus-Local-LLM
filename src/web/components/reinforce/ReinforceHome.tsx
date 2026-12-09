import { useEffect, useMemo, useState } from 'react';
import { clsx } from 'clsx';
import type { ReinforceRunSummary } from '../../../shared/protocol';
import { basename, formatRelativeTime } from '../../lib/format';
import { useReinforce } from '../../state/reinforceStore';
import { HudRing, Horizon, MiniRing, Starfield } from './brandParts';
import { DraftComposer } from './chat/DraftComposer';
import { useElementWidth, useNow, usePrefersReducedMotion } from './hooks';
import { StatusDot } from './parts';
import { hudLabelForPhase, phaseLabel, statusLabel, summaryFigures } from './reinforceLogic';

const HUD_ORDER = ['plan', 'build', 'test', 'learn'] as const;
type HudId = (typeof HUD_ORDER)[number];

/** HUD ring labels open the advanced GOAL form at the matching section. */
const HUD_TARGETS: Record<HudId, { label: string; section: string }> = {
  plan: { label: 'PLAN', section: 'goal' },
  build: { label: 'BUILD', section: 'models' },
  test: { label: 'TEST', section: 'checks' },
  learn: { label: 'LEARN', section: 'budget' },
};

/**
 * Section home (SPEC-PHASE3.md §10.1): Somnus hero with the chat-first composer ("Describe what it should build or
 * learn…"), ADVANCED SETUP → the kind chooser / forms, and recent runs.
 */
export function ReinforceHome() {
  const summaries = useReinforce((s) => s.summaries);
  const reduced = usePrefersReducedMotion();
  const [ringRef, ringWidth] = useElementWidth<HTMLDivElement>();
  const [cycle, setCycle] = useState(0);

  const running = useMemo(() => summaries.filter((x) => x.status === 'running'), [summaries]);
  const livePhase = running.length > 0 ? hudLabelForPhase(running[0].phase) : null;
  const idleLoop = running.length === 0;

  // Without a running run, the ring walks through the loop to explain it.
  useEffect(() => {
    if (!idleLoop || reduced) return;
    const timer = window.setInterval(() => setCycle((c) => (c + 1) % HUD_ORDER.length), 2400);
    return () => window.clearInterval(timer);
  }, [idleLoop, reduced]);

  const activeHud: HudId | null = idleLoop ? (reduced ? null : HUD_ORDER[cycle]) : livePhase;
  const openGoalAt = (section: string) => {
    useReinforce.getState().startNewRun('goal');
    // Two frames: the view swaps to the form, then the section exists.
    window.requestAnimationFrame(() =>
      window.requestAnimationFrame(() =>
        document
          .getElementById(`lc-rf-form-${section}`)
          ?.scrollIntoView({ behavior: reduced ? 'auto' : 'smooth', block: 'start' }),
      ),
    );
  };
  const labels = HUD_ORDER.map((id) => ({
    id,
    label: HUD_TARGETS[id].label,
    active: activeHud === id,
    onClick: () => openGoalAt(HUD_TARGETS[id].section),
  }));
  const ringSize = ringWidth > 0 ? Math.round(Math.max(240, Math.min(420, ringWidth * 0.8))) : 340;

  return (
    <div className="lc-rf-home">
      <section className="lc-rf-hero is-chat" aria-labelledby="lc-rf-hero-title">
        <div className="lc-rf-hero-bg" aria-hidden="true">
          <Starfield />
          <Horizon />
        </div>
        <div className="lc-rf-hero-grid">
          <div className="lc-rf-hero-copy">
            <span className="lc-rf-eyebrow">Autonomous. Self-improving.</span>
            <h1 id="lc-rf-hero-title" className="lc-rf-display">
              <span>Set a goal.</span>
              <span>It builds. It tests.</span>
              <strong>It learns.</strong>
            </h1>
            <p className="lc-rf-lead">
              Describe a project to improve until its checks pass, or data to act on with + and − rewards — you can
              leave the rules empty; the run works them out from your objective and the project. A coordinator drafts
              the run; then you steer it like a chat.
            </p>
            <DraftComposer />
            <div className="lc-rf-row lc-rf-hero-actions">
              <button type="button" className="lc-rf-btn lc-rf-btn-ghost" onClick={() => useReinforce.getState().showAdvanced()}>
                Advanced setup
                <span className="lc-rf-arrow" aria-hidden="true" />
              </button>
              {running.length > 0 && (
                <button type="button" className="lc-rf-btn" onClick={() => useReinforce.getState().selectRun(running[0].id)}>
                  <MiniRing size={14} spinning />
                  {running.length === 1 ? `Open “${running[0].title || 'Untitled run'}”` : `${running.length} runs active`}
                  <span className="lc-rf-arrow" aria-hidden="true" />
                </button>
              )}
            </div>
          </div>
          <div ref={ringRef} className="lc-rf-hero-ring">
            <HudRing size={ringSize} labels={labels} spinning />
          </div>
        </div>
      </section>

      {summaries.length > 0 && (
        <div className="lc-rf-home-body">
          <RecentRuns summaries={summaries} />
        </div>
      )}
    </div>
  );
}

export function RecentRuns({ summaries }: { summaries: ReinforceRunSummary[] }) {
  const now = useNow(60_000);
  const items = summaries.slice(0, 6);
  return (
    <section className="lc-rf-recent" aria-labelledby="lc-rf-recent-title">
      <div className="lc-rf-recent-head">
        <span id="lc-rf-recent-title" className="lc-rf-eyebrow">
          Recent runs
        </span>
        <span className="lc-rf-card-meta">{summaries.length}</span>
      </div>
      <ul className="lc-rf-recent-grid">
        {items.map((run) => {
          const figures = summaryFigures(run);
          return (
            <li key={run.id}>
              <button
                type="button"
                className="lc-rf-recent-card"
                data-kind={figures.kind}
                onClick={() => useReinforce.getState().selectRun(run.id)}
                title={run.workspace}
              >
                <span className="lc-rf-recent-top">
                  <StatusDot status={run.status} decorative />
                  <span className="lc-rf-recent-status">
                    {run.status === 'running' ? phaseLabel(run.phase) : statusLabel(run.status)}
                  </span>
                  <span className="lc-rf-kind-tag">{figures.kind === 'live' ? 'Live' : 'Goal'}</span>
                  <span className="lc-rf-recent-time">{formatRelativeTime(run.updatedAt, now)}</span>
                </span>
                <span className="lc-rf-recent-title">{run.title || 'Untitled run'}</span>
                <span className="lc-rf-recent-bottom">
                  <span
                    className={clsx('lc-rf-recent-score', figures.tone && `is-${figures.tone}`)}
                    title={figures.valueLabel}
                  >
                    {figures.value}
                  </span>
                  <span className="lc-rf-mono-faint">
                    {figures.detail}
                    {run.workspace ? ` · ${basename(run.workspace)}` : ''}
                  </span>
                </span>
              </button>
            </li>
          );
        })}
      </ul>
    </section>
  );
}
