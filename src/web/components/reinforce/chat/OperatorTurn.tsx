import { memo, useEffect, useMemo, useRef } from 'react';
import { clsx } from 'clsx';
import { RotateCw, TriangleAlert } from 'lucide-react';
import { shortModelName } from '../../../lib/format';
import { useApp } from '../../../state/store';
import { AssistantTurn, NoticeRow, StatusLine, SummaryRow } from '../../messages';
import { buildRenderItems, sameArray } from '../../messages/grouping';
import { MiniRing } from '../brandParts';
import { operatorTurnOutcome, sliceOperatorTurn, type OperatorTurnSlice } from './operatorLogic';
import { useOperatorSession } from './operatorSession';
import { clockTime, fullDateTime, type OperatorTurnEntry } from './threadLogic';

/**
 * One turn of the run operator agent in the run chat (§11.4): the operator session's messages from the turn's user
 * message up to the next one — thinking, answer text, tool cards with live output — plus the live status line while
 * the turn runs. The user's own text is already shown by the thread's user bubble, so it is never repeated here.
 */
export const OperatorTurn = memo(function OperatorTurn({ entry, model }: { entry: OperatorTurnEntry; model: string | null }) {
  const { sessionId, userMessageId } = entry;
  const messages = useOperatorSession((s) => s.sessions[sessionId]?.messages);
  const error = useOperatorSession((s) => s.errors[sessionId]);
  const runtime = useApp((s) => s.runtime[sessionId]);

  useEffect(() => useOperatorSession.getState().retain(sessionId), [sessionId]);

  // Keep the previous slice when this turn's messages didn't change, so older turns don't rebuild on every delta.
  const sliceRef = useRef<OperatorTurnSlice | null>(null);
  const slice = useMemo(() => {
    if (!messages) return null;
    const next = sliceOperatorTurn(messages, userMessageId);
    const prev = sliceRef.current;
    if (prev && prev.found === next.found && sameArray(prev.messages, next.messages)) return prev;
    return next;
  }, [messages, userMessageId]);
  sliceRef.current = slice;

  const items = useMemo(() => (slice ? buildRenderItems(slice.messages) : []), [slice]);
  const turnRunning = entry.status === 'running';
  const live = turnRunning && runtime?.running === true;
  const outcome = operatorTurnOutcome(entry.status);
  let lastTurn = -1;
  for (let i = items.length - 1; i >= 0; i--) {
    if (items[i].kind === 'turn') {
      lastTurn = i;
      break;
    }
  }

  let body: React.ReactNode;
  if (!messages) {
    body = error ? (
      <div className="lc-rf-callout is-error" role="alert">
        <TriangleAlert size={14} aria-hidden="true" />
        <span>{error}</span>
        <button type="button" className="lc-rf-link" onClick={() => void useOperatorSession.getState().reload(sessionId)}>
          <RotateCw size={11} aria-hidden="true" /> Retry
        </button>
      </div>
    ) : (
      <p className="lc-rf-msg-thinking">{turnRunning ? 'The operator is reading the run…' : 'Loading the operator’s reply…'}</p>
    );
  } else if (!slice?.found) {
    body = turnRunning ? (
      <p className="lc-rf-msg-thinking">The operator is reading the run…</p>
    ) : (
      <p className="lc-rf-opturn-note">This reply is no longer available (older operator messages were trimmed).</p>
    );
  } else if (items.length === 0) {
    body = turnRunning ? (
      <p className="lc-rf-msg-thinking">The operator is reading the run…</p>
    ) : (
      <p className="lc-rf-opturn-note">{entry.status === 'aborted' ? 'Stopped before replying.' : 'No reply.'}</p>
    );
  } else {
    body = items.map((item, i) => {
      switch (item.kind) {
        case 'turn':
          return <AssistantTurn key={item.key} entries={item.entries} sessionId={sessionId} live={live && i === lastTurn} isLast={i === lastTurn} />;
        case 'notice':
          return <NoticeRow key={item.key} notice={item.message} />;
        case 'summary':
          return <SummaryRow key={item.key} summary={item.message} />;
        default:
          return null;
      }
    });
  }

  return (
    <article className={clsx('lc-rf-opturn', turnRunning && 'is-running')} aria-busy={turnRunning || undefined} aria-label="Operator reply">
      <header className="lc-rf-msg-coord-head">
        <span className="lc-rf-msg-avatar" aria-hidden="true">
          <MiniRing size={14} spinning={live} />
        </span>
        <span className="lc-rf-eyebrow">Operator</span>
        {model && <span className="lc-rf-mono-faint">{shortModelName(model)}</span>}
        {outcome && <span className={clsx('lc-rf-msg-chip', `is-${outcome.tone}`)}>{outcome.label}</span>}
        <time className="lc-rf-msg-time" dateTime={Number.isFinite(entry.at) ? new Date(entry.at).toISOString() : undefined} title={fullDateTime(entry.at)}>
          {clockTime(entry.at)}
        </time>
      </header>
      <div className="lc-rf-opturn-body">
        {body}
        {live && runtime && <StatusLine runtime={runtime} />}
      </div>
    </article>
  );
});
