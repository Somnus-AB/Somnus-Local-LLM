import { useEffect, useState } from 'react';
import { LoaderCircle, RotateCw, ScrollText } from 'lucide-react';
import type { ReinforceRun, Session } from '../../../../shared/protocol';
import { reinforceApi } from '../../../api/reinforceApi';
import { reinforceLiveApi } from '../../../api/reinforceLiveApi';
import { errorMessage } from '../../../lib/format';
import { useLive } from '../../../state/liveStore';
import { Modal } from '../../common/Modal';
import { Callout, CopyButton, Hud } from './liveParts';
import {
  builderSessionIds,
  displaySourcePath,
  formatWeight,
  isRewardSourcePath,
  needsRewardApproval,
  reconstructFiles,
  rulesFormula,
  type ReconstructedFile,
} from './liveLogic';
import type { TranscriptTarget } from './TranscriptModal';

type LoadState =
  | { status: 'loading' }
  | { status: 'ready'; files: ReconstructedFile[]; source: 'server' | 'transcript' }
  | { status: 'error'; error: string };

function httpStatus(err: unknown): number | null {
  const status = (err as { status?: unknown } | null)?.status;
  return typeof status === 'number' ? status : null;
}

/** Loads the generated reward files: from the server when it serves them, else rebuilt from the builder transcripts. */
async function loadRewardFiles(run: ReinforceRun): Promise<{ files: ReconstructedFile[]; source: 'server' | 'transcript' }> {
  try {
    const res = await reinforceLiveApi.rewardSource(run.id);
    if (res && Array.isArray(res.files)) {
      return {
        source: 'server',
        files: res.files
          .filter((f) => f && typeof f.path === 'string' && typeof f.content === 'string')
          .map((f) => ({ path: displaySourcePath(f.path), content: f.content, complete: true })),
      };
    }
  } catch (err) {
    const status = httpStatus(err);
    if (status !== 404 && status !== 405 && status !== 501) throw err;
  }
  const ids = builderSessionIds(run);
  const results = await Promise.allSettled(ids.map((x) => reinforceApi.getSession(x.sessionId)));
  const sessions = results
    .filter((r): r is PromiseFulfilledResult<Session> => r.status === 'fulfilled' && !!r.value && Array.isArray(r.value.messages))
    .map((r) => r.value);
  if (ids.length > 0 && sessions.length === 0) {
    const firstError = results.find((r): r is PromiseRejectedResult => r.status === 'rejected');
    if (firstError) throw firstError.reason;
  }
  const rewardPath = run.live?.rewardFunctionPath ?? null;
  return { source: 'transcript', files: reconstructFiles(sessions, (p) => isRewardSourcePath(p, rewardPath)) };
}

export interface RewardReviewModalProps {
  run: ReinforceRun;
  open: boolean;
  onClose: () => void;
  onOpenTranscript: (target: TranscriptTarget) => void;
}

/** REVIEW & APPROVE: the generated reward function and its tests next to the rules they implement. */
export function RewardReviewModal({ run, open, onClose, onOpenTranscript }: RewardReviewModalProps) {
  if (!open) return null;
  return <ReviewBody run={run} onClose={onClose} onOpenTranscript={onOpenTranscript} />;
}

function ReviewBody({ run, onClose, onOpenTranscript }: Omit<RewardReviewModalProps, 'open'>) {
  const [state, setState] = useState<LoadState>({ status: 'loading' });
  const [attempt, setAttempt] = useState(0);
  const approving = useLive((s) => s.busy[run.id] === 'approve-reward');
  const rules = run.config.live?.rewardRules ?? [];
  const approval = needsRewardApproval(run);
  const setup = builderSessionIds(run)[0] ?? null;
  const path = run.live?.rewardFunctionPath ?? null;

  useEffect(() => {
    let cancelled = false;
    setState({ status: 'loading' });
    loadRewardFiles(run).then(
      (res) => {
        if (!cancelled) setState({ status: 'ready', ...res });
      },
      (err: unknown) => {
        if (!cancelled) setState({ status: 'error', error: errorMessage(err) });
      },
    );
    return () => {
      cancelled = true;
    };
    // Reload only when explicitly retried or the reward function changed — not on every run snapshot.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [run.id, path, attempt]);

  const approve = async () => {
    const ok = await useLive.getState().approveReward(run.id);
    if (ok) onClose();
  };

  return (
    <Modal
      open
      onClose={onClose}
      title={approval ? 'Review & approve the reward function' : 'Reward function'}
      width={980}
      footer={
        <div className="lc-rl-modal-actions">
          {setup && (
            <button
              type="button"
              className="lc-btn lc-btn-ghost lc-btn-mono"
              onClick={() => onOpenTranscript({ sessionId: setup.sessionId, title: `V${setup.version} · setup transcript` })}
            >
              <ScrollText size={12} aria-hidden="true" />
              Setup transcript
            </button>
          )}
          <span className="lc-rl-spacer" />
          <button type="button" className="lc-btn lc-btn-mono" onClick={onClose}>
            {approval ? 'Not yet' : 'Close'}
          </button>
          {approval && (
            <button type="button" className="lc-btn lc-btn-primary lc-btn-mono" onClick={() => void approve()} disabled={approving}>
              {approving && <LoaderCircle size={12} className="lc-spin" aria-hidden="true" />}
              Approve reward function
            </button>
          )}
        </div>
      }
    >
      <div className="lc-rl-review-modal">
        <div className="lc-rl-review-rules">
          <span className="lc-rl-mini-label">Rules → terms</span>
          <ul>
            {rules.map((r) => (
              <li key={r.id} className={r.sign === '-' ? 'is-neg' : 'is-pos'}>
                <span className="lc-rl-rv-sign">{r.sign === '-' ? '−' : '+'}</span>
                <code>{r.id}</code>
                <span className="lc-rl-rv-text">{r.description}</span>
                <span className="lc-rl-mono-faint">×{formatWeight(r.weight)}</span>
              </li>
            ))}
          </ul>
          <p className="lc-rl-formula">{rulesFormula(rules)}</p>
          <p className="lc-rl-hint">
            Every term must be signed by its rule and multiplied by the weight passed in at run time. Check that each
            rule measures what you meant and that the tests cover it — the policy optimizes exactly this function.
          </p>
        </div>

        {state.status === 'loading' && (
          <div className="lc-rl-test-state" role="status">
            <LoaderCircle size={14} className="lc-spin" aria-hidden="true" />
            Loading the generated code…
          </div>
        )}
        {state.status === 'error' && (
          <Callout
            tone="error"
            title="Couldn't load the reward code"
            action={
              <button type="button" className="lc-btn lc-btn-mono lc-rl-btn-sm" onClick={() => setAttempt((n) => n + 1)}>
                <RotateCw size={12} aria-hidden="true" />
                Retry
              </button>
            }
          >
            {state.error}
          </Callout>
        )}
        {state.status === 'ready' && state.files.length === 0 && (
          <Callout tone="warning" title="Code not found in the builder transcripts">
            Open <code>{path ?? '.localclaude/live/reward.*'}</code> in <code>{run.config.workspace}</code> to review it before
            approving.
          </Callout>
        )}
        {state.status === 'ready' &&
          state.files.map((f) => (
            <figure key={f.path} className="lc-rl-code">
              <figcaption>
                <code>{f.path}</code>
                {!f.complete && <Hud tone="warning">Partial</Hud>}
                <span className="lc-rl-spacer" />
                {f.content && <CopyButton text={f.content} label={`Copy ${f.path}`} />}
              </figcaption>
              {f.content ? (
                <pre>
                  <code>
                    {f.content.split('\n').map((line, i) => (
                      <span key={i} className="lc-rl-code-line">
                        {line || ' '}
                      </span>
                    ))}
                  </code>
                </pre>
              ) : (
                <p className="lc-rl-hint lc-rl-pad">
                  The builder edited this file without writing it in full, so its content can&apos;t be shown here. Open
                  it in the workspace.
                </p>
              )}
            </figure>
          ))}
        {state.status === 'ready' && state.source === 'transcript' && state.files.length > 0 && (
          <p className="lc-rl-hint">
            Rebuilt from the builder&apos;s file writes. The file in <code>{run.config.workspace}</code> is authoritative
            {state.files.some((f) => !f.complete) ? ' — some edits could not be replayed.' : '.'}
          </p>
        )}
      </div>
    </Modal>
  );
}
