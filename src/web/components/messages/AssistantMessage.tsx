import { memo, useMemo } from 'react';
import { CircleAlert, CircleSlash } from 'lucide-react';
import { clsx } from 'clsx';
import type { AssistantMessage as AssistantMessageData, ToolCall, ToolResultMessage } from '../../../shared/protocol';
import { formatDuration } from '../../lib/format';
import { CopyButton } from './CopyButton';
import { sameArray, sameEntries, turnDurationMs, turnText, type AssistantEntry, type TurnEntry } from './grouping';
import { Markdown } from './Markdown';
import { ThinkingBlock } from './ThinkingBlock';
import { ToolCallCard } from './ToolCallCard';

const NO_RESULTS: readonly (ToolResultMessage | null)[] = [];

export interface AssistantMessageProps {
  message: AssistantMessageData;
  /** Tool results aligned with message.toolCalls (null = no result yet) */
  results?: readonly (ToolResultMessage | null)[];
  sessionId: string;
  /** This message belongs to the active run (streaming / executing its tool calls) */
  live?: boolean;
}

export const AssistantMessage = memo(
  function AssistantMessage({ message, results = NO_RESULTS, sessionId, live = false }: AssistantMessageProps) {
    const streaming = live && !message.complete;
    const hasContent = message.content.trim().length > 0;
    const hasThinking = message.thinking.trim().length > 0;
    const hasTools = message.toolCalls.length > 0;
    const thinkingActive = streaming && !hasContent && !hasTools;

    if (!hasContent && !hasThinking && !hasTools && !message.error && !message.aborted) return null;

    const firstUnresolved = live ? message.toolCalls.findIndex((_, i) => !results[i]) : -1;

    return (
      <div
        className={clsx(
          'lc-assistant',
          streaming && 'is-streaming',
          hasTools && !hasContent && !hasThinking && !message.error && !message.aborted && 'is-tools-only',
          hasTools && !message.error && !message.aborted && 'ends-with-tools',
        )}
      >
        {hasThinking && (
          <ThinkingBlock
            thinking={message.thinking}
            active={thinkingActive}
            thinkingMs={message.thinkingMs}
            startedAt={message.createdAt}
          />
        )}
        {hasContent && <Markdown content={message.content} streaming={streaming} />}
        {hasTools && (
          <div className="lc-tools">
            {message.toolCalls.map((call, i) => (
              <ToolCallCard
                key={call.id || `call-${i}`}
                call={call}
                result={results[i] ?? null}
                live={live && i === firstUnresolved}
                queued={live && firstUnresolved !== -1 && i > firstUnresolved}
                sessionId={sessionId}
              />
            ))}
          </div>
        )}
        {message.error && (
          <div className="lc-msg-error" role="alert">
            <CircleAlert size={16} aria-hidden="true" />
            <span>{message.error}</span>
          </div>
        )}
        {message.aborted && !message.error && (
          <div className="lc-msg-aborted">
            <CircleSlash size={13} aria-hidden="true" />
            Interrupted
          </div>
        )}
      </div>
    );
  },
  (a, b) =>
    a.message === b.message &&
    a.sessionId === b.sessionId &&
    a.live === b.live &&
    sameArray(a.results ?? NO_RESULTS, b.results ?? NO_RESULTS),
);

/** A tool result whose call isn't in the history (corrupt / legacy data) — still shown as a tool row. */
const OrphanResult = memo(function OrphanResult({ result, sessionId }: { result: ToolResultMessage; sessionId: string }) {
  const call = useMemo<ToolCall>(
    () => ({ id: result.toolCallId, name: result.toolName, arguments: {} }),
    [result.toolCallId, result.toolName],
  );
  return (
    <div className="lc-tools">
      <ToolCallCard call={call} result={result} live={false} sessionId={sessionId} />
    </div>
  );
});

function TurnFooter({ entries, last }: { entries: readonly TurnEntry[]; last: AssistantMessageData }) {
  const hasText = entries.some((e) => e.kind === 'assistant' && e.message.content.trim() !== '');
  const durationMs = turnDurationMs(entries);
  const tps = last.usage?.tokensPerSecond ?? null;
  return (
    <div className="lc-turn-footer">
      {hasText && <CopyButton text={() => turnText(entries)} label="Copy response" />}
      {last.model && (
        <span className="lc-turn-meta" title="Model">
          {last.model}
        </span>
      )}
      {durationMs != null && durationMs > 0 && (
        <span className="lc-turn-meta" title="Total time (model + tools)">
          {formatDuration(durationMs)}
        </span>
      )}
      {tps != null && Number.isFinite(tps) && tps > 0 && (
        <span className="lc-turn-meta" title="Generation speed">
          {tps.toFixed(1)} tok/s
        </span>
      )}
    </div>
  );
}

export interface AssistantTurnProps {
  entries: readonly TurnEntry[];
  sessionId: string;
  /** The active run is producing this turn */
  live: boolean;
  /** Last turn of the conversation (footer stays visible) */
  isLast: boolean;
}

/** Consecutive assistant + tool messages rendered as one visual response with a shared footer. */
export const AssistantTurn = memo(
  function AssistantTurn({ entries, sessionId, live, isLast }: AssistantTurnProps) {
    let lastAssistantIdx = -1;
    for (let i = entries.length - 1; i >= 0; i--) {
      if (entries[i].kind === 'assistant') {
        lastAssistantIdx = i;
        break;
      }
    }
    const last = lastAssistantIdx >= 0 ? (entries[lastAssistantIdx] as AssistantEntry).message : null;
    // Error-only turns (e.g. Ollama unreachable) get no footer: there is nothing to copy or measure.
    const hasSubstance = entries.some(
      (e) => e.kind === 'orphan' || e.message.content.trim() !== '' || e.message.toolCalls.length > 0,
    );
    const showFooter = !live && last !== null && last.complete && hasSubstance;

    return (
      <div className={clsx('lc-turn', isLast && 'is-last', live && 'is-live')}>
        {entries.map((e, i) =>
          e.kind === 'assistant' ? (
            <AssistantMessage
              key={e.message.id}
              message={e.message}
              results={e.results}
              sessionId={sessionId}
              live={live && i === lastAssistantIdx}
            />
          ) : (
            <OrphanResult key={e.result.id} result={e.result} sessionId={sessionId} />
          ),
        )}
        {showFooter && last && <TurnFooter entries={entries} last={last} />}
      </div>
    );
  },
  (a, b) => a.sessionId === b.sessionId && a.live === b.live && a.isLast === b.isLast && sameEntries(a.entries, b.entries),
);
