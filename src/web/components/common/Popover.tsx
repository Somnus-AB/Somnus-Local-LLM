import { useEffect, useLayoutEffect, useRef, useState, type ReactNode, type RefObject } from 'react';
import { createPortal } from 'react-dom';

/** Contract primitive (SPEC.md §11.5). Anchored floating panel, closes on outside click / Escape. */
export interface PopoverProps {
  open: boolean;
  onClose: () => void;
  anchorRef: RefObject<HTMLElement | null>;
  placement?: 'top-start' | 'top-end' | 'bottom-start' | 'bottom-end';
  offset?: number;
  className?: string;
  /** Match the anchor's width */
  matchWidth?: boolean;
  children: ReactNode;
}

export function Popover({
  open,
  onClose,
  anchorRef,
  placement = 'bottom-start',
  offset = 6,
  className,
  matchWidth = false,
  children,
}: PopoverProps) {
  const ref = useRef<HTMLDivElement>(null);
  const [pos, setPos] = useState<{ left: number; top: number; width?: number } | null>(null);

  useLayoutEffect(() => {
    if (!open) {
      setPos(null);
      return;
    }
    const update = () => {
      const el = ref.current;
      const anchor = anchorRef.current?.getBoundingClientRect();
      if (!anchor || !el) return;
      // Measure the panel's natural height (CSS max-height still applies) before fitting it to the viewport.
      el.style.maxHeight = '';
      // offset* sizes ignore transforms — getBoundingClientRect would report the scaled size mid pop-in animation.
      const panel = { width: el.offsetWidth, height: el.offsetHeight };
      const width = matchWidth ? anchor.width : panel.width;
      let left = placement.endsWith('start') ? anchor.left : anchor.right - width;
      left = Math.max(8, Math.min(left, window.innerWidth - width - 8));

      // Prefer the requested side; flip only when the panel doesn't fit there and the other side has more room.
      // Never overlap the anchor: if neither side fits, shrink the panel (it scrolls) on the roomier side.
      const spaceAbove = Math.max(0, anchor.top - offset - 8);
      const spaceBelow = Math.max(0, window.innerHeight - anchor.bottom - offset - 8);
      let side: 'top' | 'bottom' = placement.startsWith('top') ? 'top' : 'bottom';
      if (side === 'top' && panel.height > spaceAbove && spaceBelow > spaceAbove) side = 'bottom';
      else if (side === 'bottom' && panel.height > spaceBelow && spaceAbove > spaceBelow) side = 'top';
      const available = side === 'top' ? spaceAbove : spaceBelow;
      let height = panel.height;
      if (height > available && available >= 120) {
        el.style.maxHeight = `${available}px`;
        height = available;
      }
      let top = side === 'top' ? anchor.top - offset - height : anchor.bottom + offset;
      top = Math.max(8, Math.min(top, window.innerHeight - height - 8));
      setPos((prev) =>
        prev && prev.left === left && prev.top === top && prev.width === (matchWidth ? width : undefined)
          ? prev
          : { left, top, width: matchWidth ? width : undefined },
      );
    };
    update();
    const ro = new ResizeObserver(update);
    if (ref.current) ro.observe(ref.current);
    window.addEventListener('resize', update);
    window.addEventListener('scroll', update, true);
    return () => {
      ro.disconnect();
      window.removeEventListener('resize', update);
      window.removeEventListener('scroll', update, true);
    };
  }, [open, placement, offset, anchorRef, matchWidth]);

  useEffect(() => {
    if (!open) return;
    const onDown = (e: MouseEvent) => {
      const target = e.target as Node;
      if (ref.current?.contains(target) || anchorRef.current?.contains(target)) return;
      onClose();
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        e.stopPropagation();
        onClose();
      }
    };
    document.addEventListener('mousedown', onDown);
    document.addEventListener('keydown', onKey, true);
    return () => {
      document.removeEventListener('mousedown', onDown);
      document.removeEventListener('keydown', onKey, true);
    };
  }, [open, onClose, anchorRef]);

  if (!open) return null;
  return createPortal(
    <div
      ref={ref}
      className={'lc-popover' + (className ? ' ' + className : '')}
      style={{
        position: 'fixed',
        left: pos?.left ?? -9999,
        top: pos?.top ?? -9999,
        width: pos?.width,
        visibility: pos ? 'visible' : 'hidden',
        zIndex: 1000,
      }}
    >
      {children}
    </div>,
    document.body,
  );
}
