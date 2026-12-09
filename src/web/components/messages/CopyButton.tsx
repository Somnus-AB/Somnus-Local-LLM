import { useEffect, useRef, useState, type MouseEvent } from 'react';
import { Check, Copy, X } from 'lucide-react';
import { clsx } from 'clsx';

/** Copies text via the async clipboard API, falling back to a hidden textarea + execCommand. */
export async function copyText(text: string): Promise<boolean> {
  try {
    if (typeof navigator !== 'undefined' && navigator.clipboard && window.isSecureContext) {
      await navigator.clipboard.writeText(text);
      return true;
    }
  } catch {
    // fall back below
  }
  try {
    const ta = document.createElement('textarea');
    ta.value = text;
    ta.setAttribute('readonly', '');
    ta.style.position = 'fixed';
    ta.style.top = '-9999px';
    ta.style.opacity = '0';
    document.body.appendChild(ta);
    ta.select();
    const ok = document.execCommand('copy');
    document.body.removeChild(ta);
    return ok;
  } catch {
    return false;
  }
}

export interface CopyButtonProps {
  /** Text or a lazy getter (avoids building large strings on every render) */
  text: string | (() => string);
  /** Accessible label / tooltip */
  label?: string;
  /** Render the label text next to the icon */
  showLabel?: boolean;
  className?: string;
  size?: number;
}

export function CopyButton({ text, label = 'Copy', showLabel = false, className, size = 14 }: CopyButtonProps) {
  const [state, setState] = useState<'idle' | 'copied' | 'failed'>('idle');
  const timer = useRef<number | undefined>(undefined);

  useEffect(() => () => window.clearTimeout(timer.current), []);

  const onClick = async (e: MouseEvent<HTMLButtonElement>) => {
    e.stopPropagation();
    const ok = await copyText(typeof text === 'function' ? text() : text);
    setState(ok ? 'copied' : 'failed');
    window.clearTimeout(timer.current);
    timer.current = window.setTimeout(() => setState('idle'), 1600);
  };

  const Icon = state === 'copied' ? Check : state === 'failed' ? X : Copy;
  const shown = state === 'copied' ? 'Copied' : state === 'failed' ? 'Copy failed' : label;
  return (
    <button
      type="button"
      className={clsx('lc-copy', state === 'copied' && 'is-copied', state === 'failed' && 'is-failed', className)}
      onClick={onClick}
      title={shown}
      aria-label={shown}
    >
      <Icon size={size} aria-hidden="true" />
      {showLabel && <span className="lc-copy-label">{state === 'idle' ? 'Copy' : shown}</span>}
    </button>
  );
}
