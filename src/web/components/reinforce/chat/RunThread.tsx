import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState, type WheelEvent } from 'react';
import { ArrowDown } from 'lucide-react';
import type { ReinforceRun } from '../../../../shared/protocol';
import type { RewardRule } from '../../../../shared/reinforce';
import { selectOutbox, useReinforce } from '../../../state/reinforceStore';
import { isDerivedRule, isRebuiltEvent, isRulesEvent } from '../live/rulesLogic';
import { appliedInstructionFor, impactFor, instructionImpactView, isAutopilotEvent, type InstructionImpactView } from './autopilotLogic';
import type { RunChatActions } from './chatTypes';
import { OperatorTurn } from './OperatorTurn';
import {
  ActivityRow,
  AutopilotEventRow,
  CoordinatorReply,
  EventRow,
  IterationCard,
  LearningsBlock,
  OutboxBubble,
  PolicyCard,
  RebuiltEventRow,
  RulesEventRow,
  RunStateRow,
  UserBubble,
  pendingHint,
} from './ThreadItems';
import { THREAD_PAGE, buildChatItems, type ChatItem, type UserEntry } from './threadLogic';

/** Impact views (§12.3) of the applied user entries, by entry id. */
function impactViews(run: ReinforceRun, items: readonly ChatItem[]): Map<string, InstructionImpactView> {
  const out = new Map<string, InstructionImpactView>();
  if (!Array.isArray(run.appliedInstructions) || run.appliedInstructions.length === 0) return out;
  for (const item of items) {
    if (item.kind !== 'user' || item.state !== 'applied') continue;
    const entry: UserEntry = item.entry;
    const applied = appliedInstructionFor(run, entry);
    if (applied) out.set(entry.id, instructionImpactView(applied, impactFor(run, applied.id)));
  }
  return out;
}

/** Key of the latest `retry` event: only that row counts down to the next attempt. */
function latestRetryKey(items: readonly ChatItem[]): string | null {
  for (let i = items.length - 1; i >= 0; i--) {
    const item = items[i];
    if (item.kind === 'event' && item.event === 'retry') return item.key;
  }
  return null;
}

/** Key of the latest `rules_derived` / `rules_changed` event: only that row lists the run's current derived rules. */
function latestRulesKey(items: readonly ChatItem[]): string | null {
  for (let i = items.length - 1; i >= 0; i--) {
    const item = items[i];
    if (item.kind === 'event' && isRulesEvent(item.event)) return item.key;
  }
  return null;
}

const NO_RULES: RewardRule[] = [];

/** Within this distance from the bottom the thread counts as "at the bottom" and follows new content. */
const STICK_THRESHOLD = 40;
/** "Jump to latest" appears once the user is this far away from the bottom. */
const JUMP_THRESHOLD = 200;

/**
 * The run conversation: user messages, coordinator replies, engine events, iteration / policy cards and learnings,
 * followed by the live activity (running) or the run's state (draft, paused, finished). Keeps itself pinned to the
 * bottom while new entries arrive unless the user scrolled up.
 */
export function RunThread({ run, actions }: { run: ReinforceRun; actions: RunChatActions }) {
  const outboxSelector = useMemo(() => selectOutbox(run.id), [run.id]);
  const outbox = useReinforce(outboxSelector);
  const items = useMemo(() => buildChatItems(run, outbox), [run, outbox]);
  const impacts = useMemo(() => impactViews(run, items), [run, items]);
  const retryKey = useMemo(() => latestRetryKey(items), [items]);
  const nextRetryAt = run.status === 'running' && typeof run.autopilotState?.nextRetryAt === 'number' ? run.autopilotState.nextRetryAt : null;
  const rulesKey = useMemo(() => latestRulesKey(items), [items]);
  const rewardRules = run.config.live?.rewardRules ?? NO_RULES;
  const derivedRules = useMemo(() => rewardRules.filter(isDerivedRule), [rewardRules]);
  const [limit, setLimit] = useState(THREAD_PAGE);
  const hidden = Math.max(0, items.length - limit);
  const visible = hidden > 0 ? items.slice(hidden) : items;
  const hint = pendingHint(run);
  const lastKey = visible.length > 0 ? visible[visible.length - 1].key : '';
  const outboxCount = outbox.length;

  const scrollRef = useRef<HTMLDivElement>(null);
  const contentRef = useRef<HTMLDivElement>(null);
  const stickRef = useRef(true);
  const lastTopRef = useRef(0);
  const prevOutboxRef = useRef(outboxCount);
  const [showJump, setShowJump] = useState(false);

  const scrollToBottom = useCallback((smooth = false) => {
    const el = scrollRef.current;
    if (!el) return;
    if (smooth) el.scrollTo({ top: el.scrollHeight, behavior: 'smooth' });
    else {
      el.scrollTop = el.scrollHeight;
      lastTopRef.current = el.scrollTop;
    }
  }, []);

  const syncJump = useCallback(() => {
    const el = scrollRef.current;
    if (!el) return;
    setShowJump(!stickRef.current && el.scrollHeight - el.scrollTop - el.clientHeight > JUMP_THRESHOLD);
  }, []);

  // Opening another run starts at the newest entry.
  useLayoutEffect(() => {
    stickRef.current = true;
    setLimit(THREAD_PAGE);
  }, [run.id]);

  useLayoutEffect(() => {
    // Sending a message always brings it into view.
    if (outboxCount > prevOutboxRef.current) stickRef.current = true;
    prevOutboxRef.current = outboxCount;
    if (stickRef.current) scrollToBottom();
    syncJump();
  }, [lastKey, items, outboxCount, run.status, run.phase, scrollToBottom, syncJump]);

  // Content that grows without new entries (cards expanding, markdown, images, the activity line).
  useEffect(() => {
    const scroller = scrollRef.current;
    const content = contentRef.current;
    if (!scroller || !content || typeof ResizeObserver === 'undefined') return;
    const ro = new ResizeObserver(() => {
      if (stickRef.current) scrollToBottom();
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

  const onWheel = useCallback((e: WheelEvent<HTMLDivElement>) => {
    const el = scrollRef.current;
    if (!el || e.deltaY >= 0 || Math.abs(e.deltaX) > Math.abs(e.deltaY)) return;
    if (el.scrollHeight > el.clientHeight + 1 && el.scrollTop > 0) stickRef.current = false;
  }, []);

  const showEarlier = () => {
    const el = scrollRef.current;
    const before = el ? el.scrollHeight - el.scrollTop : 0;
    stickRef.current = false;
    setLimit((n) => n + THREAD_PAGE);
    // Keep the entry the user was looking at in place.
    window.requestAnimationFrame(() => {
      if (el) el.scrollTop = el.scrollHeight - before;
    });
  };

  return (
    <div className="lc-rf-thread">
      <div ref={scrollRef} className="lc-rf-thread-scroll" onScroll={onScroll} onWheel={onWheel}>
        <div ref={contentRef} className="lc-rf-thread-content" role="log" aria-label="Run conversation" aria-live="off">
          {hidden > 0 && (
            <button type="button" className="lc-rf-thread-more" onClick={showEarlier}>
              Show {Math.min(hidden, THREAD_PAGE)} earlier {hidden === 1 ? 'entry' : 'entries'}
              <span className="lc-rf-mono-faint"> · {hidden} hidden</span>
            </button>
          )}
          {visible.map((item) => {
            switch (item.kind) {
              case 'user':
                return (
                  <UserBubble
                    key={item.key}
                    entry={item.entry}
                    state={item.state}
                    hint={hint}
                    runId={run.id}
                    impact={impacts.get(item.entry.id) ?? null}
                  />
                );
              case 'coordinator':
                return <CoordinatorReply key={item.key} run={run} entry={item.entry} onApply={actions.requestApplyPatch} />;
              case 'event':
                if (isAutopilotEvent(item.event)) {
                  return (
                    <AutopilotEventRow
                      key={item.key}
                      at={item.at}
                      kind={item.event}
                      text={item.text}
                      nextRetryAt={item.key === retryKey ? nextRetryAt : null}
                    />
                  );
                }
                if (isRulesEvent(item.event)) {
                  return (
                    <RulesEventRow
                      key={item.key}
                      at={item.at}
                      kind={item.event}
                      label={item.label}
                      text={item.text}
                      rules={item.key === rulesKey ? derivedRules : null}
                    />
                  );
                }
                if (isRebuiltEvent(item.event)) return <RebuiltEventRow key={item.key} at={item.at} text={item.text} />;
                return <EventRow key={item.key} at={item.at} label={item.label} text={item.text} tone={item.tone} />;
              case 'iteration':
                return item.iteration ? (
                  <IterationCard key={item.key} run={run} index={item.index} iteration={item.iteration} actions={actions} />
                ) : (
                  <EventRow
                    key={item.key}
                    at={item.at}
                    label={null}
                    text={item.index === 0 ? 'Baseline evaluation' : `Iteration #${item.index}`}
                    tone="default"
                  />
                );
              case 'policy':
                return (
                  <PolicyCard
                    key={item.key}
                    run={run}
                    version={item.version}
                    status={item.status}
                    text={item.text}
                    policy={item.policy}
                    actions={actions}
                  />
                );
              case 'learnings':
                return <LearningsBlock key={item.key} at={item.at} items={item.items} />;
              case 'operator':
                return <OperatorTurn key={item.key} entry={item.entry} model={run.config.builderModel || null} />;
              case 'outbox':
                return <OutboxBubble key={item.key} runId={run.id} message={item.message} />;
              default:
                return null;
            }
          })}
          <ActivityRow run={run} actions={actions} />
          <RunStateRow run={run} />
        </div>
      </div>
      {showJump && (
        <button
          type="button"
          className="lc-jump"
          onClick={() => {
            stickRef.current = true;
            setShowJump(false);
            scrollToBottom(true);
          }}
          title="Jump to latest"
          aria-label="Jump to latest"
        >
          <ArrowDown size={14} aria-hidden="true" />
          Jump to latest
        </button>
      )}
    </div>
  );
}
