import { useEffect, useRef, useState } from 'react';
import { ArrowUp, LoaderCircle, Square } from 'lucide-react';
import type { ReinforceRun } from '../../../../shared/protocol';
import { useReinforce } from '../../../state/reinforceStore';
import { runKind } from '../reinforceLogic';
import { activeOperatorTurn } from './operatorLogic';
import { useAutosize } from './useAutosize';

/** Unsent text per run, kept while navigating between runs. */
const unsent = new Map<string, string>();

const MAX_HEIGHT = 220;

function composerHint(run: ReinforceRun): string {
  const live = runKind(run) === 'live';
  switch (run.status) {
    case 'draft':
      return 'The coordinator updates the draft settings for you';
    case 'running':
      return live ? 'Used in the next improvement cycle · settings apply at the next tick' : 'Used at the next iteration';
    case 'paused':
      return 'Used when the run resumes';
    default:
      return 'Then start again to continue from the best version';
  }
}

/**
 * Bottom composer of a run chat: "Tell the run what to add or change…" — works in every status, Enter sends. While the
 * run operator is answering (§11.4) the send button becomes STOP (the operator turn only, never the run); typing more
 * still sends and the server queues it.
 */
export function RunComposer({ run }: { run: ReinforceRun }) {
  const [text, setText] = useState(() => unsent.get(run.id) ?? '');
  const [focused, setFocused] = useState(false);
  const ref = useRef<HTMLTextAreaElement>(null);
  const runId = run.id;
  const operatorWorking = activeOperatorTurn(run) !== null;
  const stopping = useReinforce((s) => !!s.operatorStopping[runId]);
  const showStop = operatorWorking && !text.trim();

  useEffect(() => {
    if (text) unsent.set(runId, text);
    else unsent.delete(runId);
  }, [runId, text]);

  useAutosize(ref, text, MAX_HEIGHT);

  useEffect(() => {
    const coarse = typeof window !== 'undefined' && window.matchMedia?.('(pointer: coarse)').matches;
    if (!coarse) ref.current?.focus({ preventScroll: true });
  }, [runId]);

  const send = () => {
    const value = text.trim();
    if (!value) return;
    setText('');
    unsent.delete(runId);
    void useReinforce.getState().sendMessage(runId, value);
    ref.current?.focus({ preventScroll: true });
  };

  const stop = () => {
    if (!operatorWorking || stopping) return;
    void useReinforce.getState().stopOperator(runId);
  };

  const hint = operatorWorking
    ? stopping
      ? 'Stopping the operator…'
      : 'The operator is working · Esc stops it · messages you send now are queued'
    : composerHint(run);

  return (
    <div className="lc-composer lc-rf-chat-composer">
      <div
        className="lc-composer-card"
        data-focused={focused || undefined}
        onMouseDown={(e) => {
          if (e.target === e.currentTarget) {
            e.preventDefault();
            ref.current?.focus();
          }
        }}
      >
        <textarea
          ref={ref}
          className="lc-composer-input"
          rows={1}
          value={text}
          placeholder={operatorWorking ? 'Add to what the operator is doing…' : 'Tell the run what to add or change…'}
          aria-label="Message to the run"
          spellCheck
          onChange={(e) => setText(e.target.value)}
          onFocus={() => setFocused(true)}
          onBlur={() => setFocused(false)}
          onKeyDown={(e) => {
            if (e.key === 'Enter' && !e.shiftKey && !e.altKey && !e.nativeEvent.isComposing) {
              e.preventDefault();
              send();
            } else if (e.key === 'Escape' && operatorWorking && !e.nativeEvent.isComposing) {
              e.preventDefault();
              stop();
            }
          }}
        />
        <div className="lc-composer-toolbar">
          <div className="lc-composer-toolbar-left">
            <span className="lc-rf-composer-hint" role={operatorWorking ? 'status' : undefined}>
              {hint}
            </span>
          </div>
          <div className="lc-composer-toolbar-right">
            <span className="lc-rf-composer-keys" aria-hidden="true">
              <kbd className="lc-kbd">Enter</kbd> send · <kbd className="lc-kbd">Shift</kbd>+<kbd className="lc-kbd">Enter</kbd> new line
            </span>
            {showStop ? (
              <button
                type="button"
                className="lc-send-btn lc-stop-btn lc-rf-opstop"
                onClick={stop}
                disabled={stopping}
                title="Stop the operator (Esc) — the run keeps going"
                aria-label="Stop the operator"
              >
                {stopping ? (
                  <LoaderCircle size={14} className="lc-spin" aria-hidden="true" />
                ) : (
                  <Square size={12} fill="currentColor" aria-hidden="true" />
                )}
                <span className="lc-stop-label">{stopping ? 'Stopping' : 'Stop'}</span>
              </button>
            ) : (
              <button
                type="button"
                className="lc-send-btn"
                onClick={send}
                disabled={!text.trim()}
                title={operatorWorking ? 'Send — queued for the operator (Enter)' : 'Send (Enter)'}
                aria-label="Send message"
              >
                <ArrowUp size={17} strokeWidth={2.4} aria-hidden="true" />
              </button>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
