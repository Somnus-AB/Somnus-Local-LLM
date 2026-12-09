import { memo, useEffect, useLayoutEffect, useRef, useState } from 'react';
import { ChevronRight } from 'lucide-react';
import { clsx } from 'clsx';
import { Markdown } from './Markdown';

export interface ThinkingBlockProps {
  thinking: string;
  /** The model is still in its thinking phase (streaming, no answer text yet) */
  active: boolean;
  /** Server-measured thinking time; null until the message completes */
  thinkingMs: number | null;
  /** When the assistant message started (fallback for the duration label) */
  startedAt: number;
}

const LIVE_TAIL_CHARS = 1600;

function formatThoughtDuration(ms: number): string {
  const s = Math.round(ms / 1000);
  if (s < 1) return 'a moment';
  if (s < 60) return `${s}s`;
  const m = Math.floor(s / 60);
  const rest = s % 60;
  return rest ? `${m}m ${rest}s` : `${m}m`;
}

export const ThinkingBlock = memo(function ThinkingBlock({ thinking, active, thinkingMs, startedAt }: ThinkingBlockProps) {
  const [open, setOpen] = useState(false);
  const [estimateMs, setEstimateMs] = useState<number | null>(null);
  const wasActive = useRef(active);
  const bodyRef = useRef<HTMLDivElement>(null);

  // Freeze a duration estimate when the thinking phase ends before the server reports thinkingMs.
  useEffect(() => {
    if (wasActive.current && !active) setEstimateMs(Math.max(0, Date.now() - startedAt));
    wasActive.current = active;
  }, [active, startedAt]);

  // Keep the expanded live view pinned to the newest thoughts.
  useLayoutEffect(() => {
    if (active && open && bodyRef.current) bodyRef.current.scrollTop = bodyRef.current.scrollHeight;
  }, [thinking, active, open]);

  const ms = thinkingMs ?? estimateMs;
  const label = active ? 'Thinking…' : ms != null ? `Thought for ${formatThoughtDuration(ms)}` : 'Thought process';
  const tail = active && !open ? thinking.slice(-LIVE_TAIL_CHARS) : '';

  return (
    <div className={clsx('lc-think', active && 'is-active', open && 'is-open')}>
      <button
        type="button"
        className="lc-think-header"
        onClick={() => setOpen((v) => !v)}
        aria-expanded={open}
        title={open ? 'Hide thinking' : 'Show thinking'}
      >
        <span className={clsx('lc-think-label', active && 'lc-shimmer')}>{label}</span>
        <ChevronRight size={14} className="lc-think-chevron" aria-hidden="true" />
      </button>
      {active && !open && tail.trim() !== '' && (
        <div className="lc-think-live" aria-hidden="true">
          <div>{tail}</div>
        </div>
      )}
      {open && (
        <div ref={bodyRef} className="lc-think-body">
          {active ? <div className="lc-think-plain">{thinking}</div> : <Markdown content={thinking} />}
        </div>
      )}
    </div>
  );
});
