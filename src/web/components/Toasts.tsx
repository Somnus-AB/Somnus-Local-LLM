import { memo, useEffect, useRef, useState } from 'react';
import { X } from 'lucide-react';
import { useApp } from '../state/store';
import type { Toast } from '../state/storeTypes';

const LEVEL_LABEL: Record<Toast['level'], string> = {
  info: 'Notice',
  success: 'Done',
  warning: 'Warning',
  error: 'Error',
};

/** Bottom-right toast stack. Auto-dismiss after 5 s (errors 8 s); hovering or focusing a toast pauses its timer. */
export default function Toasts() {
  const toasts = useApp((s) => s.toasts);
  const dismiss = useApp((s) => s.dismissToast);
  return (
    <div className="lc-toasts" role="region" aria-label="Notifications">
      {toasts.map((toast) => (
        <ToastItem key={toast.id} toast={toast} onDismiss={dismiss} />
      ))}
    </div>
  );
}

const ToastItem = memo(function ToastItem({ toast, onDismiss }: { toast: Toast; onDismiss(id: string): void }) {
  const [paused, setPaused] = useState(false);
  const remaining = useRef(toast.level === 'error' ? 8000 : 5000);

  useEffect(() => {
    if (paused) return;
    const started = Date.now();
    const timer = window.setTimeout(() => onDismiss(toast.id), Math.max(remaining.current, 1500));
    return () => {
      window.clearTimeout(timer);
      remaining.current -= Date.now() - started;
    };
  }, [paused, toast.id, onDismiss]);

  const level = LEVEL_LABEL[toast.level] ? toast.level : 'info';
  return (
    <div
      className="lc-toast"
      data-level={level}
      data-paused={paused || undefined}
      role={level === 'error' ? 'alert' : 'status'}
      onMouseEnter={() => setPaused(true)}
      onMouseLeave={() => setPaused(false)}
      onFocus={() => setPaused(true)}
      onBlur={() => setPaused(false)}
    >
      <div className="lc-toast-body">
        <div className="lc-toast-level">
          <span className="lc-toast-dot" aria-hidden="true" />
          {LEVEL_LABEL[level]}
        </div>
        <div className="lc-toast-message">{toast.message}</div>
      </div>
      <button
        type="button"
        className="lc-icon-btn lc-icon-btn-xs lc-toast-close"
        onClick={() => onDismiss(toast.id)}
        aria-label="Dismiss notification"
        title="Dismiss"
      >
        <X size={13} />
      </button>
    </div>
  );
});
