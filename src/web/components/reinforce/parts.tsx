import { clsx } from 'clsx';
import type { ReinforceStatus } from '../../../shared/protocol';
import { statusLabel } from './reinforceLogic';

/** Small square status indicator (running pulses). */
export function StatusDot({ status, decorative = false }: { status: ReinforceStatus; decorative?: boolean }) {
  return (
    <span
      className={clsx('lc-rf-dot', `is-${status}`)}
      role={decorative ? undefined : 'img'}
      aria-label={decorative ? undefined : statusLabel(status)}
      aria-hidden={decorative || undefined}
    />
  );
}

/** Bordered mono status label with a dot. */
export function StatusChip({ status }: { status: ReinforceStatus }) {
  return (
    <span className={clsx('lc-rf-status', `is-${status}`)}>
      <StatusDot status={status} decorative />
      {statusLabel(status)}
    </span>
  );
}

/** Uppercase mono section label. */
export function Eyebrow({ children, tone }: { children: React.ReactNode; tone?: 'danger' | 'warning' }) {
  return <span className={clsx('lc-rf-eyebrow', tone && `is-${tone}`)}>{children}</span>;
}
