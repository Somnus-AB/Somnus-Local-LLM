import { useCallback, useEffect, useLayoutEffect, type RefObject } from 'react';

/**
 * Grows a textarea with its content up to `maxHeight`. Re-measures when the value changes and when the textarea's
 * width changes (a measurement taken while the layout is still settling would otherwise stick).
 */
export function useAutosize(ref: RefObject<HTMLTextAreaElement | null>, value: string, maxHeight: number): void {
  const resize = useCallback(() => {
    const el = ref.current;
    if (!el) return;
    el.style.height = 'auto';
    const full = el.scrollHeight;
    el.style.height = `${Math.min(full, maxHeight)}px`;
    el.style.overflowY = full > maxHeight ? 'auto' : 'hidden';
  }, [ref, maxHeight]);

  useLayoutEffect(() => {
    resize();
  }, [resize, value]);

  useEffect(() => {
    const el = ref.current;
    if (!el || typeof ResizeObserver === 'undefined') return;
    let width = el.clientWidth;
    const observer = new ResizeObserver(() => {
      if (el.clientWidth === width) return;
      width = el.clientWidth;
      resize();
    });
    observer.observe(el);
    return () => observer.disconnect();
  }, [ref, resize]);
}
