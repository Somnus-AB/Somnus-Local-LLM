import { clsx } from 'clsx';
import { PRODUCT_NAME, WORDMARK, WORDMARK_SUB } from './identity';

/** The Somnus mark: a thin circle with a smaller circle inside. Colored by tokens (theme-aware). */
export function LogoMark({ size = 24, className }: { size?: number; className?: string }) {
  return (
    <svg
      className={clsx('lc-logo-mark', className)}
      width={size}
      height={size}
      viewBox="0 0 32 32"
      aria-hidden="true"
      focusable="false"
    >
      <circle className="lc-logo-mark-outer" cx="16" cy="16" r="15" />
      <circle className="lc-logo-mark-inner" cx="16" cy="16" r="5.6" />
    </svg>
  );
}

/** Mark + "SOMNUS" wordmark with the small mono "AI DEVTOOL" label. `compact` shows the mark only. */
export function Logo({ compact = false }: { compact?: boolean }) {
  return (
    <span className="lc-logo" data-compact={compact || undefined} role="img" aria-label={PRODUCT_NAME} title={PRODUCT_NAME}>
      <LogoMark size={compact ? 26 : 28} />
      {!compact && (
        <span className="lc-logo-text" aria-hidden="true">
          <span className="lc-logo-word">{WORDMARK}</span>
          <span className="lc-logo-sub">{WORDMARK_SUB}</span>
        </span>
      )}
    </span>
  );
}
