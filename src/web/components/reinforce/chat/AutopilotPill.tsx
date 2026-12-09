import { clsx } from 'clsx';
import { LoaderCircle, Zap } from 'lucide-react';
import { AUTOPILOT_EXPLANATION } from './autopilotLogic';

/**
 * "AUTOPILOT" pill (SPEC-PHASE3.md §13.2): a switch in the run header (hot toggle) and in the home composer. On =
 * the run never waits for the user — retries, self-heals, resumes after restarts; only STOP ends it.
 */
export function AutopilotPill({
  on,
  onToggle,
  busy = false,
  disabled = false,
  size = 'md',
  title,
}: {
  on: boolean;
  onToggle: (next: boolean) => void;
  busy?: boolean;
  disabled?: boolean;
  size?: 'md' | 'sm';
  /** Tooltip (default explains the state) */
  title?: string;
}) {
  const label = on
    ? `Autopilot on — ${AUTOPILOT_EXPLANATION}. Click to turn it off.`
    : 'Autopilot off — failures pause the run and questions wait for you. Click to turn it on (also turns YOLO on).';
  return (
    <button
      type="button"
      role="switch"
      aria-checked={on}
      aria-label={on ? 'Autopilot on' : 'Autopilot off'}
      className={clsx('lc-rf-hud lc-rf-autopill', on ? 'is-on' : 'is-off', size === 'sm' && 'is-sm', busy && 'is-busy')}
      disabled={disabled || busy}
      title={title ?? label}
      onClick={() => onToggle(!on)}
    >
      {busy ? <LoaderCircle size={11} className="lc-spin" aria-hidden="true" /> : <Zap size={11} aria-hidden="true" />}
      Autopilot
      <span className="lc-rf-autopill-state" aria-hidden="true">
        {on ? 'On' : 'Off'}
      </span>
    </button>
  );
}
