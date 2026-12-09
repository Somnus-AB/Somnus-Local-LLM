import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState, type WheelEvent } from 'react';
import { ArrowDown } from 'lucide-react';
import type { Session } from '../../../shared/protocol';
import { useApp } from '../../state/store';
import { AssistantTurn } from './AssistantMessage';
import { buildRenderItems, liveTurnIndex, type RenderItem } from './grouping';
import { NoticeRow } from './NoticeRow';
import { StatusLine } from './StatusLine';
import { SummaryRow } from './SummaryRow';
import { UserMessage } from './UserMessage';

/** Within this distance from the bottom the list counts as "at the bottom" and follows new content. */
const STICK_THRESHOLD = 32;
/** "Jump to latest" appears once the user is this far away from the bottom. */
const JUMP_THRESHOLD = 160;
/** Layout changes this soon after new messages (images decoding, code highlighting) still keep the list pinned. */
const SETTLE_MS = 1500;

function lastTurnIndex(items: readonly RenderItem[]): number {
  for (let i = items.length - 1; i >= 0; i--) {
    const kind = items[i].kind;
    if (kind === 'turn') return i;
    if (kind === 'user') return -1;
  }
  return -1;
}

function lastUserKey(items: readonly RenderItem[]): string | null {
  for (let i = items.length - 1; i >= 0; i--) if (items[i].kind === 'user') return items[i].key;
  return null;
}

export interface MessageListProps {
  session: Session;
}

/**
 * The conversation transcript. Owns its scroll container (fills the flex parent), keeps it pinned to the bottom while
 * content streams unless the user scrolls up, and offers "Jump to latest" when away from the bottom.
 */
export function MessageList({ session }: MessageListProps) {
  const runtime = useApp((s) => s.runtime[session.id]);
  const running = runtime?.running === true;

  const items = useMemo(() => buildRenderItems(session.messages), [session.messages]);
  const liveIdx = liveTurnIndex(items, running);
  const lastTurnIdx = lastTurnIndex(items);
  const lastUser = lastUserKey(items);

  const scrollRef = useRef<HTMLDivElement>(null);
  const contentRef = useRef<HTMLDivElement>(null);
  const stickRef = useRef(true);
  const lastTopRef = useRef(0);
  const runningRef = useRef(running);
  const changedAtRef = useRef(0);
  const prevSessionRef = useRef<string | null>(null);
  const prevLastUserRef = useRef<string | null>(lastUser);
  const [showJump, setShowJump] = useState(false);

  const scrollToBottom = useCallback((smooth = false) => {
    const el = scrollRef.current;
    if (!el) return;
    if (smooth) {
      el.scrollTo({ top: el.scrollHeight, behavior: 'smooth' });
    } else {
      el.scrollTop = el.scrollHeight;
      lastTopRef.current = el.scrollTop;
    }
  }, []);

  const syncJump = useCallback(() => {
    const el = scrollRef.current;
    if (!el) return;
    const dist = el.scrollHeight - el.scrollTop - el.clientHeight;
    setShowJump(!stickRef.current && dist > JUMP_THRESHOLD);
  }, []);

  // After every render that changed the transcript: follow the bottom when pinned.
  useLayoutEffect(() => {
    runningRef.current = running;
    changedAtRef.current = performance.now();
    const sessionChanged = prevSessionRef.current !== session.id;
    const newUserMessage = lastUser !== null && prevLastUserRef.current !== lastUser;
    prevSessionRef.current = session.id;
    prevLastUserRef.current = lastUser;
    // Opening a session or sending a message always brings the newest content into view.
    if (sessionChanged || newUserMessage) stickRef.current = true;
    if (stickRef.current) scrollToBottom();
    syncJump();
  }, [session.id, items, running, runtime?.status, lastUser, scrollToBottom, syncJump]);

  // Content that grows without a transcript change (thinking expanding, live tool output, images, composer resize).
  useEffect(() => {
    const scroller = scrollRef.current;
    const content = contentRef.current;
    if (!scroller || !content || typeof ResizeObserver === 'undefined') return;
    const ro = new ResizeObserver((entries) => {
      const viewportResized = entries.some((e) => e.target === scroller);
      const settling = performance.now() - changedAtRef.current < SETTLE_MS;
      // While idle, don't yank the view when the user expands a tool card or thinking block.
      if (stickRef.current && (viewportResized || runningRef.current || settling)) scrollToBottom();
      syncJump();
    });
    ro.observe(scroller);
    ro.observe(content);
    return () => ro.disconnect();
  }, [scrollToBottom, syncJump]);

  const onScroll = useCallback(() => {
    const el = scrollRef.current;
    if (!el) return;
    const top = el.scrollTop;
    const dist = el.scrollHeight - top - el.clientHeight;
    const movedUp = top < lastTopRef.current - 1;
    lastTopRef.current = top;
    if (movedUp) {
      if (dist > STICK_THRESHOLD) stickRef.current = false;
    } else if (dist <= STICK_THRESHOLD) {
      stickRef.current = true;
    }
    syncJump();
  }, [syncJump]);

  // A wheel/trackpad gesture upwards is an explicit intent to stop following, even before the list actually moves.
  const onWheel = useCallback((e: WheelEvent<HTMLDivElement>) => {
    const el = scrollRef.current;
    if (!el || e.deltaY >= 0 || Math.abs(e.deltaX) > Math.abs(e.deltaY)) return;
    if (el.scrollHeight > el.clientHeight + 1 && el.scrollTop > 0) stickRef.current = false;
  }, []);

  const jumpToLatest = () => {
    stickRef.current = true;
    setShowJump(false);
    scrollToBottom(true);
  };

  return (
    <div className="lc-msglist">
      <div ref={scrollRef} className="lc-msglist-scroll" onScroll={onScroll} onWheel={onWheel}>
        <div ref={contentRef} className="lc-msglist-content" aria-label="Conversation">
          {items.map((item, i) => {
            switch (item.kind) {
              case 'user':
                return <UserMessage key={item.key} message={item.message} />;
              case 'turn':
                return (
                  <AssistantTurn
                    key={item.key}
                    entries={item.entries}
                    sessionId={session.id}
                    live={i === liveIdx}
                    isLast={i === lastTurnIdx}
                  />
                );
              case 'summary':
                return <SummaryRow key={item.key} summary={item.message} />;
              case 'notice':
                return <NoticeRow key={item.key} notice={item.message} />;
              default:
                return null;
            }
          })}
          {running && runtime && <StatusLine runtime={runtime} />}
        </div>
      </div>
      {showJump && (
        <button type="button" className="lc-jump" onClick={jumpToLatest} title="Jump to latest" aria-label="Jump to latest">
          <ArrowDown size={14} aria-hidden="true" />
          Jump to latest
        </button>
      )}
    </div>
  );
}
