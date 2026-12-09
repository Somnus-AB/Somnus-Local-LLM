import { useEffect, useRef, useState } from 'react';
import { clsx } from 'clsx';
import { ArrowUp, LoaderCircle, TriangleAlert } from 'lucide-react';
import { useReinforce } from '../../../state/reinforceStore';
import { MiniRing } from '../brandParts';
import { AUTOPILOT_EXPLANATION } from './autopilotLogic';
import { AutopilotPill } from './AutopilotPill';
import { FolderChip } from './FolderChip';
import { DRAFT_EXAMPLES, guessKind, type DraftKindChoice } from './threadLogic';
import { useAutosize } from './useAutosize';

const MAX_HEIGHT = 320;

const KIND_CHOICES: readonly { id: DraftKindChoice; label: string; title: string }[] = [
  { id: 'auto', label: 'Auto', title: 'Let the coordinator decide from your description' },
  { id: 'goal', label: 'Goal', title: 'Build & improve a project: tests, browser, score' },
  { id: 'live', label: 'Live', title: 'Learn from data every X seconds with + / − rewards' },
];

/**
 * Chat-first run creation (SPEC-PHASE3.md §10.1): "Describe what it should build or learn…" + folder chip + GOAL / LIVE
 * / AUTO → POST /draft → the new run's chat opens with SETTINGS. State lives in the Reinforce store.
 */
export function DraftComposer() {
  const draft = useReinforce((s) => s.homeDraft);
  const drafting = useReinforce((s) => s.drafting);
  const error = useReinforce((s) => s.draftError);
  const request = useReinforce((s) => s.newRunRequest);
  const [focused, setFocused] = useState(false);
  const ref = useRef<HTMLTextAreaElement>(null);
  const rootRef = useRef<HTMLDivElement>(null);
  const seenRequest = useRef(request);
  const store = useReinforce.getState;
  const hasText = draft.text.trim() !== '';
  const guess = draft.kind === 'auto' && hasText ? guessKind(draft.text) : null;

  useEffect(() => {
    const coarse = typeof window !== 'undefined' && window.matchMedia?.('(pointer: coarse)').matches;
    if (!coarse) ref.current?.focus({ preventScroll: true });
  }, []);

  // NEW RUN (sidebar button, Ctrl+N) moves focus to the composer.
  useEffect(() => {
    if (request === seenRequest.current) return;
    seenRequest.current = request;
    rootRef.current?.scrollIntoView({ block: 'nearest', behavior: 'smooth' });
    ref.current?.focus({ preventScroll: true });
  }, [request]);

  useAutosize(ref, draft.text, MAX_HEIGHT);

  const submit = () => {
    if (!hasText || drafting) return;
    void store().createDraft();
  };

  return (
    <div ref={rootRef} className="lc-rf-draft">
      <div className="lc-composer lc-rf-draft-composer" data-variant="hero">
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
            rows={2}
            value={draft.text}
            disabled={drafting}
            placeholder="Describe what it should build or learn…"
            aria-label="Describe what the run should build or learn"
            onChange={(e) => store().setHomeDraft({ text: e.target.value })}
            onFocus={() => setFocused(true)}
            onBlur={() => setFocused(false)}
            onKeyDown={(e) => {
              if (e.key === 'Enter' && !e.shiftKey && !e.altKey && !e.nativeEvent.isComposing) {
                e.preventDefault();
                submit();
              }
            }}
          />
          <div className="lc-composer-toolbar">
            <div className="lc-composer-toolbar-left">
              <FolderChip value={draft.workspace} goal={draft.text} onChange={(workspace) => store().setHomeDraft({ workspace })} disabled={drafting} />
              <div className="lc-rf-kindtoggle" role="radiogroup" aria-label="Run kind">
                {KIND_CHOICES.map((choice) => (
                  <button
                    key={choice.id}
                    type="button"
                    role="radio"
                    aria-checked={draft.kind === choice.id}
                    className={clsx('lc-rf-kindtoggle-btn', draft.kind === choice.id && 'is-on')}
                    disabled={drafting}
                    title={choice.title}
                    onClick={() => store().setHomeDraft({ kind: choice.id })}
                  >
                    {choice.label}
                  </button>
                ))}
              </div>
              <AutopilotPill
                size="sm"
                on={draft.autopilot}
                disabled={drafting}
                onToggle={(autopilot) => store().setHomeDraft({ autopilot })}
                title={
                  draft.autopilot
                    ? `Autopilot + YOLO on — ${AUTOPILOT_EXPLANATION}. Click to draft without autopilot.`
                    : 'Autopilot off — the run pauses on failures and waits for your approvals. Click to turn it on.'
                }
              />
            </div>
            <div className="lc-composer-toolbar-right">
              {drafting && (
                <span className="lc-rf-draft-busy" role="status">
                  <MiniRing size={14} spinning />
                  Drafting the run…
                </span>
              )}
              <button
                type="button"
                className="lc-send-btn"
                onClick={submit}
                disabled={!hasText || drafting}
                title="Draft the run (Enter)"
                aria-label="Draft the run"
              >
                {drafting ? (
                  <LoaderCircle size={16} className="lc-spin" aria-hidden="true" />
                ) : (
                  <ArrowUp size={17} strokeWidth={2.4} aria-hidden="true" />
                )}
              </button>
            </div>
          </div>
        </div>
      </div>

      {error && (
        <div className="lc-rf-callout is-error" role="alert">
          <TriangleAlert size={14} aria-hidden="true" />
          <span>{error}</span>
        </div>
      )}

      <p className="lc-rf-draft-note">
        {drafting
          ? 'The coordinator is turning your description into a run. Nothing starts until you press START.'
          : guess === 'live'
            ? 'Auto → probably LIVE: acts on incoming data and learns from + and − rewards — you can leave the rules empty, it works them out from your objective and the project.'
            : guess === 'goal'
              ? 'Auto → probably GOAL: builds the project, scores it with checks and keeps what improves.'
              : 'A coordinator drafts the setup and explains it in the run chat. Nothing starts until you press START.'}
      </p>
      <p className={clsx('lc-rf-draft-note lc-rf-draft-auto', draft.autopilot ? 'is-on' : 'is-off')} data-testid="autopilot-note">
        {draft.autopilot ? (
          <>
            <strong>Autopilot + YOLO on</strong> — {AUTOPILOT_EXPLANATION}.
          </>
        ) : (
          <>
            <strong>Autopilot off</strong> — failures pause the run and the builder waits for your approvals.
          </>
        )}
      </p>

      <div className="lc-rf-draft-examples" role="list" aria-label="Examples">
        {DRAFT_EXAMPLES.map((example, i) => (
          <button
            key={example.label}
            type="button"
            role="listitem"
            className="lc-empty-chip lc-rf-draft-example"
            disabled={drafting}
            title={example.text}
            onClick={() => {
              store().setHomeDraft({ text: example.text });
              ref.current?.focus();
            }}
          >
            <span className="lc-empty-chip-index" aria-hidden="true">
              {String(i + 1).padStart(2, '0')}
            </span>
            <span className="lc-rf-kind-tag">{example.kind === 'live' ? 'Live' : 'Goal'}</span>
            {example.label}
          </button>
        ))}
      </div>
    </div>
  );
}
