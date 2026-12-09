import { useCallback, useEffect, useRef, useState, type RefObject } from 'react';

export interface MenuKeyEvent {
  key: string;
  shiftKey?: boolean;
  ctrlKey?: boolean;
  metaKey?: boolean;
  altKey?: boolean;
  preventDefault(): void;
}

/** Imperative handle the composer uses to forward textarea key presses to an open inline menu. */
export interface MenuHandle {
  /** Returns true when the menu consumed the key (preventDefault already called). */
  handleKeyDown(e: MenuKeyEvent): boolean;
}

/**
 * Keyboard navigation state for a vertical menu: ArrowUp/Down (wrapping, skipping disabled), Home/End,
 * Enter/Tab select. `handleKey` returns true when it consumed the event (and already called preventDefault).
 */
export function useMenuNavigation(opts: {
  count: number;
  isDisabled?: (index: number) => boolean;
  onSelect: (index: number) => void;
  /** also select with Tab (default true) */
  tabSelects?: boolean;
}) {
  const { count, isDisabled, onSelect, tabSelects = true } = opts;
  const [active, setActive] = useState(0);

  const enabled = useCallback((i: number) => i >= 0 && i < count && !(isDisabled?.(i) ?? false), [count, isDisabled]);

  // keep the active index on an enabled, in-range item
  useEffect(() => {
    if (count === 0) return;
    if (enabled(active)) return;
    for (let i = 0; i < count; i++) {
      if (enabled(i)) {
        setActive(i);
        return;
      }
    }
  }, [count, active, enabled]);

  const move = useCallback(
    (delta: 1 | -1) => {
      if (count === 0) return;
      setActive((cur) => {
        let i = cur;
        for (let step = 0; step < count; step++) {
          i = (i + delta + count) % count;
          if (enabled(i)) return i;
        }
        return cur;
      });
    },
    [count, enabled],
  );

  const handleKey = useCallback(
    (e: MenuKeyEvent): boolean => {
      if (e.altKey || e.ctrlKey || e.metaKey) return false;
      switch (e.key) {
        case 'ArrowDown':
          e.preventDefault();
          move(1);
          return true;
        case 'ArrowUp':
          e.preventDefault();
          move(-1);
          return true;
        case 'Home':
        case 'End': {
          if (count === 0) return false;
          e.preventDefault();
          const order = Array.from({ length: count }, (_, i) => (e.key === 'Home' ? i : count - 1 - i));
          const target = order.find((i) => enabled(i));
          if (target !== undefined) setActive(target);
          return true;
        }
        case 'Enter':
        case 'Tab': {
          if (e.key === 'Tab' && (!tabSelects || e.shiftKey)) return false;
          if (!enabled(active)) return false;
          e.preventDefault();
          onSelect(active);
          return true;
        }
        default:
          return false;
      }
    },
    [move, count, enabled, active, onSelect, tabSelects],
  );

  return { active, setActive, handleKey };
}

/** Scrolls the element marked `data-active="true"` inside the container into view when `active` changes. */
export function useScrollActiveIntoView(containerRef: RefObject<HTMLElement | null>, active: number, open = true) {
  const last = useRef(-1);
  useEffect(() => {
    if (!open) {
      last.current = -1;
      return;
    }
    if (last.current === active) return;
    last.current = active;
    const el = containerRef.current?.querySelector<HTMLElement>('[data-active="true"]');
    el?.scrollIntoView({ block: 'nearest' });
  });
}

/**
 * Runs `fn` after the next paint — on the next animation frame, or after 50 ms if frames are paused
 * (hidden/occluded window) — whichever comes first. Popovers are `visibility: hidden` until positioned, so focusing
 * inside them has to wait for that. Returns a cancel function.
 */
export function afterPaint(fn: () => void): () => void {
  let done = false;
  let raf = 0;
  let timer: number | undefined;
  const cancel = () => {
    done = true;
    if (raf) cancelAnimationFrame(raf);
    if (timer !== undefined) window.clearTimeout(timer);
  };
  const run = () => {
    if (done) return;
    cancel();
    fn();
  };
  raf = requestAnimationFrame(run);
  timer = window.setTimeout(run, 50);
  return cancel;
}

/** Controlled-or-uncontrolled open state for pickers. */
export function useOpenState(openProp: boolean | undefined, onOpenChange: ((open: boolean) => void) | undefined) {
  const [inner, setInner] = useState(false);
  const open = openProp ?? inner;
  const setOpen = useCallback(
    (next: boolean) => {
      if (openProp === undefined) setInner(next);
      onOpenChange?.(next);
    },
    [openProp, onOpenChange],
  );
  return [open, setOpen] as const;
}
