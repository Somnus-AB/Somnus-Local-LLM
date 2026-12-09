import { useEffect, useMemo, useRef, useState, type KeyboardEvent, type ReactNode } from 'react';
import { clsx } from 'clsx';
import { Check, CircleAlert, Copy, Info, Lock, ShieldAlert, TriangleAlert } from 'lucide-react';
import type { ModelInfo, ReinforceStatus } from '../../../../shared/protocol';
import type { LiveMetrics, LivePolicyStatus } from '../../../../shared/reinforce';
import { Modal } from '../../common/Modal';
import { modelGroups, statusLabel } from '../reinforceLogic';
import { FEED_STATUS_LABELS, VERSION_STATUS_LABELS, formatReward, prettyJson } from './liveLogic';

/** Shared building blocks of the LIVE wizard and dashboard (Somnus style, `lc-rl-*` classes). */

export function LiveField({
  label,
  htmlFor,
  hint,
  error,
  optional,
  locked,
  className,
  children,
}: {
  label: string;
  htmlFor?: string;
  hint?: ReactNode;
  error?: string | null;
  optional?: boolean;
  /** Reason the setting can't change right now: the control is disabled and the reason replaces the hint */
  locked?: string | null;
  className?: string;
  children: ReactNode;
}) {
  return (
    <div className={clsx('lc-rl-field', error && !locked && 'is-invalid', locked && 'is-locked', className)}>
      <label className="lc-rl-label" htmlFor={htmlFor}>
        {label}
        {optional && !locked && <span className="lc-rl-opt">Optional</span>}
        {locked && <LockBadge />}
      </label>
      {locked ? (
        <fieldset className="lc-rl-fieldset" disabled>
          {children}
        </fieldset>
      ) : (
        children
      )}
      {locked ? (
        <p className="lc-rl-hint lc-rl-lock-hint">{locked}</p>
      ) : error ? (
        <p className="lc-rl-error" role="alert">
          {error}
        </p>
      ) : hint ? (
        <p className="lc-rl-hint">{hint}</p>
      ) : null}
    </div>
  );
}

/** Small "LOCKED" mark for settings that can't change in the run's current status. */
export function LockBadge() {
  return (
    <span className="lc-rl-lock">
      <Lock size={9} aria-hidden="true" />
      Locked
    </span>
  );
}

/** Disables every control inside while `locked`, and explains why. */
export function LockedGroup({ locked, children }: { locked: string | null | undefined; children: ReactNode }) {
  if (!locked) return <>{children}</>;
  return (
    <div className="lc-rl-locked-group">
      <p className="lc-rl-lock-note">
        <LockBadge />
        <span>{locked}</span>
      </p>
      <fieldset className="lc-rl-fieldset" disabled>
        {children}
      </fieldset>
    </div>
  );
}

export interface SegmentedOption<T extends string> {
  value: T;
  label: string;
  title?: string;
  tone?: 'danger';
}

/** Square radio group with arrow-key navigation. */
export function Segmented<T extends string>({
  id,
  value,
  options,
  onChange,
  ariaLabel,
  disabled,
}: {
  id?: string;
  value: T;
  options: readonly SegmentedOption<T>[];
  onChange: (value: T) => void;
  ariaLabel: string;
  disabled?: boolean;
}) {
  const ref = useRef<HTMLDivElement>(null);
  const onKeyDown = (e: KeyboardEvent<HTMLDivElement>) => {
    if (e.key !== 'ArrowLeft' && e.key !== 'ArrowRight' && e.key !== 'ArrowUp' && e.key !== 'ArrowDown') return;
    e.preventDefault();
    const i = Math.max(0, options.findIndex((o) => o.value === value));
    const delta = e.key === 'ArrowLeft' || e.key === 'ArrowUp' ? -1 : 1;
    const next = options[(i + delta + options.length) % options.length];
    onChange(next.value);
    window.requestAnimationFrame(() =>
      ref.current?.querySelector<HTMLButtonElement>(`[data-value="${CSS.escape(next.value)}"]`)?.focus(),
    );
  };
  return (
    <div id={id} ref={ref} className="lc-rl-seg" role="radiogroup" aria-label={ariaLabel} onKeyDown={onKeyDown}>
      {options.map((o) => (
        <button
          key={o.value}
          type="button"
          role="radio"
          data-value={o.value}
          aria-checked={value === o.value}
          tabIndex={value === o.value ? 0 : -1}
          className={clsx('lc-rl-seg-btn', value === o.value && 'is-on', o.tone && `is-${o.tone}`)}
          title={o.title}
          disabled={disabled}
          onClick={() => onChange(o.value)}
        >
          {o.label}
        </button>
      ))}
    </div>
  );
}

/**
 * Number input that allows free typing: valid values commit immediately, anything else is clamped (or reverted) on
 * blur / Enter. `allowEmpty` maps an empty field to null.
 */
export function DecimalInput({
  id,
  value,
  min,
  max,
  integer = false,
  allowEmpty = false,
  placeholder,
  onChange,
  ariaLabel,
  invalid,
  disabled,
  className,
}: {
  id?: string;
  value: number | null;
  min: number;
  max: number;
  integer?: boolean;
  allowEmpty?: boolean;
  placeholder?: string;
  onChange: (value: number | null) => void;
  ariaLabel?: string;
  invalid?: boolean;
  disabled?: boolean;
  className?: string;
}) {
  const shown = value === null ? '' : String(value);
  const [text, setText] = useState(shown);
  useEffect(() => setText(shown), [shown]);

  const parse = (raw: string): number | null | undefined => {
    const t = raw.trim().replace(',', '.');
    if (t === '') return allowEmpty ? null : undefined;
    const n = Number(t);
    if (!Number.isFinite(n) || (integer && !Number.isInteger(n)) || n < min || n > max) return undefined;
    return n;
  };

  const commit = () => {
    const parsed = parse(text);
    if (parsed !== undefined) {
      if (parsed !== value) onChange(parsed);
      return;
    }
    const n = Number(text.trim().replace(',', '.'));
    if (text.trim() === '' || !Number.isFinite(n)) {
      setText(shown);
      return;
    }
    const clamped = Math.min(max, Math.max(min, integer ? Math.round(n) : n));
    setText(String(clamped));
    if (clamped !== value) onChange(clamped);
  };

  return (
    <input
      id={id}
      className={clsx('lc-input lc-rl-num', className)}
      type="text"
      inputMode={integer ? 'numeric' : 'decimal'}
      value={text}
      placeholder={placeholder}
      aria-label={ariaLabel}
      aria-invalid={invalid || undefined}
      disabled={disabled}
      autoComplete="off"
      onChange={(e) => {
        setText(e.target.value);
        const parsed = parse(e.target.value);
        if (parsed !== undefined && parsed !== value) onChange(parsed);
      }}
      onBlur={commit}
      onKeyDown={(e) => {
        if (e.key === 'Enter') {
          e.preventDefault();
          commit();
        }
      }}
    />
  );
}

export function Switch({
  id,
  checked,
  onChange,
  label,
  danger = false,
  disabled,
}: {
  id?: string;
  checked: boolean;
  onChange: (checked: boolean) => void;
  label: string;
  danger?: boolean;
  disabled?: boolean;
}) {
  return (
    <button
      id={id}
      type="button"
      role="switch"
      aria-checked={checked}
      aria-label={label}
      disabled={disabled}
      className={clsx('lc-rl-switch', checked && 'is-on', danger && 'is-danger')}
      onClick={() => onChange(!checked)}
    >
      <span className="lc-rl-switch-track" aria-hidden="true">
        <span className="lc-rl-switch-knob" />
      </span>
      <span className="lc-rl-switch-text" aria-hidden="true">
        {checked ? 'On' : 'Off'}
      </span>
    </button>
  );
}

/** Native select of installed models, tool-capable models first. */
export function ModelPicker({
  id,
  value,
  models,
  onChange,
  emptyLabel,
  invalid,
}: {
  id: string;
  value: string | null;
  models: ModelInfo[];
  onChange: (value: string | null) => void;
  /** Adds a leading "null" option with this label */
  emptyLabel?: string;
  invalid?: boolean;
}) {
  const groups = useMemo(() => modelGroups(models), [models]);
  const installed = !value || models.some((m) => m.name === value);
  const meta = (m: ModelInfo) => [m.parameterSize, m.isCloud ? 'cloud' : null].filter(Boolean).join(' · ');
  const option = (m: ModelInfo) => (
    <option key={m.name} value={m.name}>
      {m.name}
      {meta(m) ? `  ·  ${meta(m)}` : ''}
    </option>
  );
  return (
    <select
      id={id}
      className="lc-input lc-rl-select"
      value={value ?? ''}
      aria-invalid={invalid || undefined}
      onChange={(e) => onChange(e.target.value || null)}
    >
      {emptyLabel !== undefined ? (
        <option value="">{emptyLabel}</option>
      ) : (
        !value && (
          <option value="" disabled>
            {models.length === 0 ? 'No models found' : 'Choose a model'}
          </option>
        )
      )}
      {value && !installed && <option value={value}>{value} (not installed)</option>}
      {groups.tools.length > 0 && <optgroup label="Native tool calling">{groups.tools.map(option)}</optgroup>}
      {groups.other.length > 0 && <optgroup label="No native tool calling">{groups.other.map(option)}</optgroup>}
    </select>
  );
}

export function RewardChip({ value, error }: { value: number | null; error?: string | null }) {
  const tone = error ? 'error' : value === null ? 'pending' : value > 0 ? 'pos' : value < 0 ? 'neg' : 'zero';
  const title = error ? `Error: ${error}` : value === null ? 'Reward not known yet' : `Reward ${formatReward(value)}`;
  return (
    <span className={clsx('lc-rl-reward', `is-${tone}`)} title={title}>
      {error ? 'ERR' : value === null ? '···' : formatReward(value)}
    </span>
  );
}

export function RunStatusChip({ status }: { status: ReinforceStatus }) {
  return (
    <span className={clsx('lc-rl-chip', `is-run-${status}`)}>
      <span className="lc-rl-chip-dot" aria-hidden="true" />
      {statusLabel(status)}
    </span>
  );
}

export function VersionStatusChip({ status }: { status: LivePolicyStatus }) {
  return (
    <span className={clsx('lc-rl-chip', `is-v-${status}`)}>
      <span className="lc-rl-chip-dot" aria-hidden="true" />
      {VERSION_STATUS_LABELS[status] ?? status}
    </span>
  );
}

export function FeedStatusChip({ status }: { status: LiveMetrics['feedStatus'] }) {
  return (
    <span className={clsx('lc-rl-chip', `is-feed-${status}`)}>
      <span className="lc-rl-chip-dot" aria-hidden="true" />
      {FEED_STATUS_LABELS[status] ?? status}
    </span>
  );
}

export function Hud({ children, tone, title }: { children: ReactNode; tone?: 'danger' | 'warning' | 'success'; title?: string }) {
  return (
    <span className={clsx('lc-hud-label lc-rl-hud', tone && `is-${tone}`)} title={title}>
      {children}
    </span>
  );
}

export function JsonBlock({ value, maxHeight }: { value: unknown; maxHeight?: number }) {
  return (
    <pre className="lc-rl-json" style={maxHeight ? { maxHeight } : undefined}>
      {prettyJson(value)}
    </pre>
  );
}

export function CopyButton({ text, label }: { text: string; label: string }) {
  const [copied, setCopied] = useState(false);
  useEffect(() => {
    if (!copied) return;
    const t = window.setTimeout(() => setCopied(false), 1500);
    return () => window.clearTimeout(t);
  }, [copied]);
  const copy = async () => {
    try {
      await navigator.clipboard.writeText(text);
      setCopied(true);
    } catch {
      setCopied(false);
    }
  };
  return (
    <button type="button" className="lc-icon-btn lc-rl-copy" onClick={() => void copy()} aria-label={label} title={copied ? 'Copied' : label}>
      {copied ? <Check size={13} aria-hidden="true" /> : <Copy size={13} aria-hidden="true" />}
    </button>
  );
}

const CALLOUT_ICONS = {
  info: Info,
  success: Check,
  warning: TriangleAlert,
  danger: ShieldAlert,
  error: CircleAlert,
} as const;

export function Callout({
  tone,
  title,
  children,
  action,
}: {
  tone: keyof typeof CALLOUT_ICONS;
  title?: string;
  children?: ReactNode;
  action?: ReactNode;
}) {
  const Icon = CALLOUT_ICONS[tone];
  return (
    <div className={clsx('lc-rl-callout', `is-${tone}`)} role={tone === 'danger' || tone === 'error' ? 'alert' : 'status'}>
      <Icon size={15} className="lc-rl-callout-icon" aria-hidden="true" />
      <div className="lc-rl-callout-body">
        {title && <span className="lc-rl-callout-title">{title}</span>}
        {children && <div className="lc-rl-callout-text">{children}</div>}
      </div>
      {action && <div className="lc-rl-callout-action">{action}</div>}
    </div>
  );
}

/** Square confirmation dialog on the shared Modal primitive. */
export function LiveConfirm({
  open,
  title,
  children,
  confirmLabel,
  danger = false,
  onConfirm,
  onCancel,
}: {
  open: boolean;
  title: string;
  children: ReactNode;
  confirmLabel: string;
  danger?: boolean;
  onConfirm: () => unknown;
  onCancel: () => void;
}) {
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
      width={480}
      footer={
        <div className="lc-rl-modal-actions">
          <button type="button" className="lc-btn lc-btn-ghost lc-btn-mono" onClick={onCancel}>
            Cancel
          </button>
          <button
            type="button"
            className={clsx('lc-btn lc-btn-mono', danger ? 'lc-btn-danger' : 'lc-btn-primary')}
            onClick={() => void confirm()}
            disabled={busy}
            autoFocus
          >
            {confirmLabel}
          </button>
        </div>
      }
    >
      <div className="lc-rl-confirm">{children}</div>
    </Modal>
  );
}
