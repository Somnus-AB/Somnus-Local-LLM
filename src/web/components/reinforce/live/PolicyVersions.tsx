import { useState } from 'react';
import { clsx } from 'clsx';
import { Crown, FolderOpen, ScrollText, Undo2 } from 'lucide-react';
import type { ReinforceRun } from '../../../../shared/protocol';
import type { LivePolicyVersion } from '../../../../shared/reinforce';
import { formatRelativeTime } from '../../../lib/format';
import { useLive } from '../../../state/liveStore';
import { useNow } from '../hooks';
import { Callout, CopyButton, LiveConfirm, VersionStatusChip } from './liveParts';
import { formatPct, formatReward, sortVersionsDesc, versionAction, versionReplayDelta } from './liveLogic';
import { signalWeightLabel, summaryEntries, versionChange } from './signalsView';
import type { TranscriptTarget } from './TranscriptModal';
import type { SignalSummaryEntry } from '../../../../shared/reinforce';

/** "name · role ×weight" list of the signals a version trades on, most important first. */
function SignalList({ entries }: { entries: SignalSummaryEntry[] }) {
  return (
    <ol className="lc-rl-sigsum">
      {entries.map((e, i) => (
        <li key={`${i}:${e.name}`}>
          <strong>{e.name}</strong>
          {e.role && <span className="lc-rl-sigsum-role"> · {e.role}</span>}
          {signalWeightLabel(e.weight) && <em className="lc-rl-sigsum-weight">{signalWeightLabel(e.weight)}</em>}
        </li>
      ))}
    </ol>
  );
}

type ConfirmState = { action: 'promote' | 'rollback'; version: LivePolicyVersion } | null;

export interface PolicyVersionsProps {
  run: ReinforceRun;
  onOpenTranscript: (target: TranscriptTarget) => void;
}

/** Policy versions timeline: status, replay vs champion, shadow / live reward, approach, transcript, PROMOTE / ROLLBACK. */
export function PolicyVersions({ run, onOpenTranscript }: PolicyVersionsProps) {
  const busy = useLive((s) => s.busy[run.id]);
  const now = useNow(60_000);
  const [confirm, setConfirm] = useState<ConfirmState>(null);
  const live = run.live ?? null;
  const versions = live ? sortVersionsDesc(live.versions) : [];
  const actionMode = run.config.live?.actionMode ?? 'shadow';

  return (
    <section className="lc-rl-card lc-rl-versions" aria-label="Policy versions">
      <header className="lc-rl-card-head">
        <div className="lc-rl-card-titles">
          <span className="lc-eyebrow">Policy versions</span>
          <span className="lc-rl-mono-faint">
            {live?.championVersion !== null && live?.championVersion !== undefined ? `Champion V${live.championVersion}` : 'No champion yet'}
            {live?.challengerVersion !== null && live?.challengerVersion !== undefined ? ` · challenger V${live.challengerVersion}` : ''}
          </span>
        </div>
      </header>

      {versions.length === 0 ? (
        <p className="lc-rl-hint lc-rl-pad">
          During setup the builder writes the reward function, its tests and <strong>V1</strong> — a simple baseline
          policy. Every improvement cycle adds a challenger here.
        </p>
      ) : (
        <ol className="lc-rl-vlist">
          {versions.map((v) => {
            const action = versionAction(run, v);
            const delta = versionReplayDelta(v);
            const isChampion = v.status === 'champion' || live?.championVersion === v.version;
            const signals = summaryEntries(v.signalSummary);
            const change = versionChange(versions, v);
            return (
              <li key={v.version} className={clsx('lc-rl-version', `is-${v.status}`)}>
                <span className="lc-rl-version-node" aria-hidden="true" />
                <div className="lc-rl-version-body">
                  <div className="lc-rl-version-head">
                    <span className="lc-rl-version-n">V{v.version}</span>
                    <VersionStatusChip status={v.status} />
                    <span className="lc-rl-mono-faint">{formatRelativeTime(v.createdAt, now)}</span>
                    {v.commit && <span className="lc-rl-mono-faint">{v.commit.slice(0, 7)}</span>}
                    <span className="lc-rl-spacer" />
                    {v.sessionId && (
                      <button
                        type="button"
                        className="lc-btn lc-btn-mono lc-rl-btn-sm"
                        onClick={() => onOpenTranscript({ sessionId: v.sessionId!, title: `V${v.version} · builder transcript` })}
                      >
                        <ScrollText size={12} aria-hidden="true" />
                        Transcript
                      </button>
                    )}
                    {action && (
                      <button
                        type="button"
                        className={clsx('lc-btn lc-btn-mono lc-rl-btn-sm', action === 'promote' && 'lc-btn-primary')}
                        disabled={!!busy}
                        onClick={() => setConfirm({ action, version: v })}
                      >
                        {action === 'promote' ? <Crown size={12} aria-hidden="true" /> : <Undo2 size={12} aria-hidden="true" />}
                        {action === 'promote' ? 'Promote' : 'Rollback'}
                      </button>
                    )}
                  </div>

                  {isChampion && signals.length > 0 && (
                    <div className="lc-rl-version-signals is-headline" data-testid="champion-signals">
                      <span className="lc-rl-mini-label">Trades on · most important first</span>
                      <SignalList entries={signals} />
                    </div>
                  )}

                  {(v.approach || v.summary) && (
                    <p className="lc-rl-version-text">
                      {v.approach && <strong>{v.approach}</strong>}
                      {v.approach && v.summary && ' — '}
                      {v.summary}
                    </p>
                  )}

                  {!isChampion && signals.length > 0 && (
                    <details className="lc-rl-version-learnings lc-rl-version-signals">
                      <summary>
                        Trades on {signals.length} {signals.length === 1 ? 'signal' : 'signals'}
                      </summary>
                      <SignalList entries={signals} />
                    </details>
                  )}

                  {change && (change.known || v.status !== 'building') && (
                    <div className={clsx('lc-rl-version-change', !change.known && 'is-unknown', change.same && 'is-same')} data-testid="what-changed">
                      <span className="lc-rl-mini-label">What changed vs V{change.fromVersion}</span>
                      {!change.known ? (
                        <p className="lc-rl-hint">Neither V{change.fromVersion} nor V{v.version} reported which signals it trades on.</p>
                      ) : change.same ? (
                        <p className="lc-rl-hint">Same signals, roles and weights as V{change.fromVersion}.</p>
                      ) : (
                        <ul className="lc-rl-version-change-lines">
                          {change.lines.map((line, i) => (
                            <li key={`${i}:${line}`}>{line}</li>
                          ))}
                        </ul>
                      )}
                    </div>
                  )}

                  <dl className="lc-rl-version-metrics">
                    <div>
                      <dt>Replay</dt>
                      <dd>
                        {formatReward(v.replayReward)}
                        {v.baselineReplayReward !== null && <small>vs champion {formatReward(v.baselineReplayReward)}</small>}
                        {delta && (
                          <span className={clsx('lc-rl-delta', delta.abs >= 0 ? 'is-pos' : 'is-neg')}>
                            {formatPct(delta.pct) || formatReward(delta.abs)}
                          </span>
                        )}
                      </dd>
                    </div>
                    <div>
                      <dt>Shadow</dt>
                      <dd>
                        {formatReward(v.shadowReward)}
                        <small>{v.shadowSteps} steps</small>
                      </dd>
                    </div>
                    <div>
                      <dt>Live</dt>
                      <dd>
                        {formatReward(v.liveReward)}
                        <small>{v.liveSteps} steps</small>
                      </dd>
                    </div>
                  </dl>

                  <div className="lc-rl-version-path">
                    <FolderOpen size={12} aria-hidden="true" />
                    <code title={v.path}>{v.path}</code>
                    <CopyButton text={v.path} label={`Copy the V${v.version} folder path`} />
                  </div>

                  {v.error && <Callout tone="error">{v.error}</Callout>}

                  {v.learnings.length > 0 && (
                    <details className="lc-rl-version-learnings">
                      <summary>
                        {v.learnings.length} {v.learnings.length === 1 ? 'learning' : 'learnings'}
                      </summary>
                      <ul>
                        {v.learnings.map((l, i) => (
                          <li key={i}>{l}</li>
                        ))}
                      </ul>
                    </details>
                  )}
                </div>
              </li>
            );
          })}
        </ol>
      )}

      <LiveConfirm
        open={!!confirm}
        title={confirm ? (confirm.action === 'promote' ? `Promote V${confirm.version.version}?` : `Roll back to V${confirm.version.version}?`) : ''}
        confirmLabel={confirm?.action === 'rollback' ? 'Roll back' : 'Promote'}
        danger={actionMode === 'live'}
        onCancel={() => setConfirm(null)}
        onConfirm={async () => {
          const c = confirm;
          setConfirm(null);
          if (!c) return;
          if (c.action === 'promote') await useLive.getState().promote(run.id, c.version.version);
          else await useLive.getState().rollback(run.id, c.version.version);
        }}
      >
        {confirm && (
          <>
            <p>
              V{confirm.version.version} replaces{' '}
              {live?.championVersion !== null && live?.championVersion !== undefined ? `V${live.championVersion}` : 'the current policy'} as the
              champion from the next observation on
              {confirm.action === 'promote' && confirm.version.status === 'rejected'
                ? ', although it lost its evaluation.'
                : '.'}
            </p>
            {actionMode === 'live' && (
              <p className="lc-rl-confirm-warning">This run is in LIVE action mode: V{confirm.version.version} will act for real.</p>
            )}
          </>
        )}
      </LiveConfirm>
    </section>
  );
}
