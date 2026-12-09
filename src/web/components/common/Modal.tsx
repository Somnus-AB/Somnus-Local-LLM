import { useEffect, type ReactNode } from 'react';
import { createPortal } from 'react-dom';
import { X } from 'lucide-react';

/** Contract primitive (SPEC.md §11.5). Centered dialog with backdrop; Escape / backdrop click closes. */
export interface ModalProps {
  open: boolean;
  onClose: () => void;
  title?: ReactNode;
  width?: number;
  footer?: ReactNode;
  children: ReactNode;
}

export function Modal({ open, onClose, title, width = 560, footer, children }: ModalProps) {
  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        e.stopPropagation();
        onClose();
      }
    };
    document.addEventListener('keydown', onKey, true);
    return () => document.removeEventListener('keydown', onKey, true);
  }, [open, onClose]);

  if (!open) return null;
  return createPortal(
    <div
      className="lc-modal-backdrop"
      onMouseDown={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div className="lc-modal" style={{ width }} role="dialog" aria-modal="true">
        {title !== undefined && (
          <div className="lc-modal-header">
            <h2>{title}</h2>
            <button type="button" className="lc-icon-btn lc-modal-close" onClick={onClose} aria-label="Close" title="Close (Esc)">
              <X size={16} aria-hidden="true" />
            </button>
          </div>
        )}
        <div className="lc-modal-body">{children}</div>
        {footer && <div className="lc-modal-footer">{footer}</div>}
      </div>
    </div>,
    document.body,
  );
}
