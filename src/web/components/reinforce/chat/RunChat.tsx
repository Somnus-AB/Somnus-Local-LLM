import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { RotateCw } from 'lucide-react';
import type { ReinforceIteration, ReinforceRun } from '../../../../shared/protocol';
import type { LivePolicyVersion } from '../../../../shared/reinforce';
import { basename } from '../../../lib/format';
import { useLive } from '../../../state/liveStore';
import { useReinforce } from '../../../state/reinforceStore';
import { MiniRing } from '../brandParts';
import { ChildPrompts } from '../ChildPrompts';
import { ConfirmModal } from '../ConfirmModal';
import { activeBuilder } from '../live/liveLogic';
import { activeIteration, runKind, shortCommit } from '../reinforceLogic';
import { ScreenshotLightbox, type LightboxImage } from '../ScreenshotLightbox';
import { SectionErrorBoundary } from '../SectionErrorBoundary';
import type { RunChatActions, SessionViewTarget } from './chatTypes';
import { RunComposer } from './RunComposer';
import { useOperatorSession } from './operatorSession';
import { RunMetricsStrip } from './RunMetricsStrip';
import { RunSidePanel } from './RunSidePanel';
import { RunThread } from './RunThread';
import { RunTopBar } from './RunTopBar';
import { SessionViewModal } from './SessionViewModal';
import { patchEnablesLiveActions, type CoordinatorEntry } from './threadLogic';

type ConfirmState =
  | { kind: 'restore'; iteration: ReinforceIteration }
  | { kind: 'delete' }
  | { kind: 'version'; version: LivePolicyVersion; action: 'promote' | 'rollback' }
  | { kind: 'patch'; entry: CoordinatorEntry }
  | null;

/** A Reinforce run as a chat (SPEC-PHASE3.md §10.1), for goal and LIVE runs alike. */
export function RunChat({ runId }: { runId: string }) {
  const run = useReinforce((s) => s.runs[runId]);
  const error = useReinforce((s) => s.runErrors[runId]);

  useEffect(() => {
    void useReinforce.getState().loadRun(runId);
  }, [runId]);

  if (!run) {
    return (
      <div className="lc-rf-chat-state">
        {error ? (
          <>
            <span className="lc-rf-eyebrow is-danger">Run unavailable</span>
            <p>{error}</p>
            <div className="lc-rf-row">
              <button type="button" className="lc-rf-btn" onClick={() => useReinforce.getState().showHome()}>
                All runs
              </button>
              <button type="button" className="lc-rf-btn" onClick={() => void useReinforce.getState().loadRun(runId)}>
                <RotateCw size={13} aria-hidden="true" />
                Retry
              </button>
            </div>
          </>
        ) : (
          <>
            <MiniRing size={28} spinning />
            <span className="lc-rf-eyebrow">Loading run</span>
          </>
        )}
      </div>
    );
  }

  return <RunChatLoaded run={run} />;
}

function RunChatLoaded({ run }: { run: ReinforceRun }) {
  const panelOpen = useReinforce((s) => s.panel.open);
  const panelTab = useReinforce((s) => s.panel.tab);
  const [session, setSession] = useState<SessionViewTarget | null>(null);
  const [lightbox, setLightbox] = useState<{ images: LightboxImage[]; index: number } | null>(null);
  const [confirm, setConfirm] = useState<ConfirmState>(null);
  const runRef = useRef(run);
  runRef.current = run;
  const kind = runKind(run);
  const title = run.title || 'Untitled run';

  const actions = useMemo<RunChatActions>(
    () => ({
      openSession: (target) => setSession(target),
      requestRestore: (iteration) => setConfirm({ kind: 'restore', iteration }),
      openImages: (images, index) => setLightbox({ images, index }),
      requestVersionAction: (version, action) => setConfirm({ kind: 'version', version, action }),
      requestApplyPatch: (entry) => {
        const current = runRef.current;
        if (patchEnablesLiveActions(entry.configPatch, current.config)) setConfirm({ kind: 'patch', entry });
        else void useReinforce.getState().resolvePatch(current.id, entry.id, 'apply');
      },
    }),
    [],
  );

  // Pending permission / question of the builder session that is working right now (non-YOLO runs).
  const prompt = useMemo(() => {
    if (kind === 'live') {
      const builder = activeBuilder(run);
      return builder ? { sessionId: builder.sessionId, label: `Policy v${builder.version}` } : null;
    }
    const current = activeIteration(run);
    return current?.sessionId
      ? { sessionId: current.sessionId, label: current.index === 0 ? 'Baseline' : `Iteration #${current.index}` }
      : null;
  }, [kind, run]);

  // Keep the operator session loaded while the chat is open (its turns, prompts and consoles).
  const operatorSessionId = run.operatorSessionId ?? null;
  useEffect(() => (operatorSessionId ? useOperatorSession.getState().retain(operatorSessionId) : undefined), [operatorSessionId]);

  const closeLightbox = useCallback(() => setLightbox(null), []);
  const changeLightboxIndex = useCallback((index: number) => setLightbox((lb) => (lb ? { ...lb, index } : lb)), []);
  const liveActionMode = run.config.live?.actionMode === 'live';

  return (
    <div className="lc-rf-chat" data-kind={kind} data-panel={panelOpen ? panelTab : undefined}>
      <RunTopBar run={run} onRequestDelete={() => setConfirm({ kind: 'delete' })} />
      <RunMetricsStrip run={run} />
      <div className="lc-rf-chat-body">
        <div className="lc-rf-chat-main">
          <SectionErrorBoundary label="Run conversation" resetKey={run.id}>
            <RunThread run={run} actions={actions} />
          </SectionErrorBoundary>
          <div className="lc-rf-chat-dock">
            {operatorSessionId && operatorSessionId !== prompt?.sessionId && (
              <ChildPrompts key={`op:${operatorSessionId}`} sessionId={operatorSessionId} label="Operator" role="operator" />
            )}
            {prompt && <ChildPrompts key={prompt.sessionId} sessionId={prompt.sessionId} label={prompt.label} />}
            <RunComposer key={run.id} run={run} />
          </div>
        </div>
        {panelOpen && <RunSidePanel run={run} actions={actions} />}
      </div>

      <SessionViewModal target={session} onClose={() => setSession(null)} />
      <ScreenshotLightbox
        images={lightbox?.images ?? []}
        index={lightbox ? lightbox.index : null}
        onIndexChange={changeLightboxIndex}
        onClose={closeLightbox}
      />

      <ConfirmModal
        open={confirm?.kind === 'restore'}
        title="Restore this version?"
        message={
          confirm?.kind === 'restore' ? (
            <>
              The run branch in <strong>{basename(run.config.workspace)}</strong> is reset to commit{' '}
              <code>{shortCommit(confirm.iteration.commit)}</code> from{' '}
              {confirm.iteration.index === 0 ? 'the baseline' : `iteration #${confirm.iteration.index}`}. Uncommitted changes
              in the folder are discarded.
            </>
          ) : null
        }
        confirmLabel="Restore"
        danger
        onCancel={() => setConfirm(null)}
        onConfirm={async () => {
          if (confirm?.kind !== 'restore') return;
          const index = confirm.iteration.index;
          setConfirm(null);
          await useReinforce.getState().restore(run.id, index);
        }}
      />
      <ConfirmModal
        open={confirm?.kind === 'delete'}
        title="Delete run?"
        message={
          <>
            <strong>{title}</strong>, its conversation and its {kind === 'live' ? 'policy' : 'iteration'} history will be
            permanently deleted. Files in the project folder stay. This can&apos;t be undone.
          </>
        }
        confirmLabel="Delete"
        danger
        onCancel={() => setConfirm(null)}
        onConfirm={async () => {
          setConfirm(null);
          await useReinforce.getState().deleteRun(run.id);
        }}
      />
      <ConfirmModal
        open={confirm?.kind === 'version'}
        title={
          confirm?.kind === 'version'
            ? confirm.action === 'promote'
              ? `Promote policy v${confirm.version.version}?`
              : `Roll back to policy v${confirm.version.version}?`
            : ''
        }
        message={
          confirm?.kind === 'version' ? (
            <>
              {confirm.action === 'promote'
                ? `v${confirm.version.version} becomes the champion. The runner switches to it at the next observation.`
                : `v${confirm.version.version} becomes the champion again; the current champion is retired.`}
              {liveActionMode && (
                <>
                  {' '}
                  <strong>Live actions are on:</strong> this policy may place orders, send messages or change systems.
                </>
              )}
            </>
          ) : null
        }
        confirmLabel={confirm?.kind === 'version' && confirm.action === 'rollback' ? 'Roll back' : 'Promote'}
        danger={liveActionMode}
        onCancel={() => setConfirm(null)}
        onConfirm={async () => {
          if (confirm?.kind !== 'version') return;
          const { version, action } = confirm;
          setConfirm(null);
          if (action === 'promote') await useLive.getState().promote(run.id, version.version);
          else await useLive.getState().rollback(run.id, version.version);
        }}
      />
      <ConfirmModal
        open={confirm?.kind === 'patch'}
        title="Turn on live actions?"
        message={
          <>
            The coordinator proposes switching the action mode to <strong>Live</strong>. The policy may then place orders,
            send messages or change systems. You are responsible for what it does.
          </>
        }
        confirmLabel="Apply and allow live actions"
        danger
        onCancel={() => setConfirm(null)}
        onConfirm={async () => {
          if (confirm?.kind !== 'patch') return;
          const entry = confirm.entry;
          setConfirm(null);
          await useReinforce.getState().resolvePatch(run.id, entry.id, 'apply');
        }}
      />
    </div>
  );
}
