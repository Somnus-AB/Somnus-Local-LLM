import { useState, type ReactNode } from 'react';
import { clsx } from 'clsx';
import { Modal } from '../common/Modal';

export interface ConfirmModalProps {
  open: boolean;
  title: string;
  message: ReactNode;
  confirmLabel: string;
  danger?: boolean;
  onConfirm: () => unknown;
  onCancel: () => void;
}

/** Square Somnus confirmation dialog built on the shared Modal primitive. */
export function ConfirmModal({ open, title, message, confirmLabel, danger = false, onConfirm, onCancel }: ConfirmModalProps) {
  const [busy, setBusy] = useState(false);
  const confirm = async () => {
    if (busy) return;
    setBusy(true);
    try {
      await onConfirm();
    } finally {
      setBusy(false);
    }
  };
  return (
    <Modal
      open={open}
      onClose={onCancel}
      title={title}
      width={460}
      footer={
        <div className="lc-rf-modal-actions">
          <button type="button" className="lc-rf-btn lc-rf-btn-ghost" onClick={onCancel}>
            Cancel
          </button>
          <button
            type="button"
            className={clsx('lc-rf-btn', danger ? 'lc-rf-btn-danger' : 'lc-rf-btn-primary')}
            onClick={() => void confirm()}
            disabled={busy}
            autoFocus
          >
            {confirmLabel}
          </button>
        </div>
      }
    >
      <div className="lc-rf-confirm">{message}</div>
    </Modal>
  );
}
