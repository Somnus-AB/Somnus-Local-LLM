import { useEffect, useMemo, useState, type ReactNode } from 'react';
import { clsx } from 'clsx';
import type { ModelInfo } from '../../../shared/protocol';
import { modelFitsGpu } from '../../../shared/modelFit';
import { useApp } from '../../state/store';
import { modelGroups } from './reinforceLogic';

export interface FieldProps {
  label: string;
  htmlFor?: string;
  hint?: ReactNode;
  optional?: boolean;
  error?: string | null;
  className?: string;
  /** Shown next to the label when the field can't be edited right now (e.g. "Pause the run to change this") */
  locked?: string | null;
  children: ReactNode;
}

export function Field({ label, htmlFor, hint, optional, error, className, locked, children }: FieldProps) {
  return (
    <div className={clsx('lc-rf-field', error && 'is-invalid', locked && 'is-locked', className)}>
      <label className="lc-rf-label" htmlFor={htmlFor}>
        {label}
        {optional && <span className="lc-rf-label-opt">Optional</span>}
        {locked && <span className="lc-rf-label-lock">{locked}</span>}
      </label>
      {children}
      {error ? (
        <p className="lc-rf-field-error" role="alert">
          {error}
        </p>
      ) : hint ? (
        <p className="lc-rf-hint">{hint}</p>
      ) : null}
    </div>
  );
}

export interface FormSectionProps {
  id: string;
  n: string;
  title: string;
  hint?: ReactNode;
  optional?: boolean;
  aside?: ReactNode;
  children: ReactNode;
}

export function FormSection({ id, n, title, hint, optional, aside, children }: FormSectionProps) {
  return (
    <section className="lc-rf-fsec" id={`lc-rf-form-${id}`} aria-labelledby={`lc-rf-form-${id}-title`}>
      <div className="lc-rf-fsec-head">
        <div className="lc-rf-fsec-titles">
          <span className="lc-rf-fsec-n" aria-hidden="true">
            {n}
          </span>
          <h3 id={`lc-rf-form-${id}-title`} className="lc-rf-fsec-title">
            {title}
            {optional && <span className="lc-rf-label-opt">Optional</span>}
          </h3>
        </div>
        {aside && <div className="lc-rf-fsec-aside">{aside}</div>}
      </div>
      {hint && <p className="lc-rf-fsec-hint">{hint}</p>}
      <div className="lc-rf-fsec-body">{children}</div>
    </section>
  );
}

export function Toggle({
  id,
  checked,
  onChange,
  label,
  danger = false,
  disabled = false,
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
      className={clsx('lc-rf-switch', checked && 'is-on', danger && 'is-danger')}
      onClick={() => onChange(!checked)}
    >
      <span className="lc-rf-switch-track" aria-hidden="true">
        <span className="lc-rf-switch-knob" />
      </span>
      <span className="lc-rf-switch-text" aria-hidden="true">
        {checked ? 'On' : 'Off'}
      </span>
    </button>
  );
}

function roundTo(n: number, integer: boolean): number {
  return integer ? Math.round(n) : Math.round(n * 1000) / 1000;
}

/**
 * Number input that allows free typing and commits a clamped value (immediately when valid, on blur otherwise).
 * Integers by default; `integer={false}` accepts decimals.
 */
export function NumberInput({
  id,
  value,
  min,
  max,
  onChange,
  ariaLabel,
  disabled = false,
  integer = true,
  step,
}: {
  id?: string;
  value: number;
  min: number;
  max: number;
  onChange: (value: number) => void;
  ariaLabel?: string;
  disabled?: boolean;
  integer?: boolean;
  step?: number;
}) {
  const [text, setText] = useState(String(value));
  useEffect(() => setText(String(value)), [value]);
  const commit = () => {
    const n = Number(text);
    const next = text.trim() === '' || !Number.isFinite(n) ? value : roundTo(Math.min(max, Math.max(min, n)), integer);
    setText(String(next));
    if (next !== value) onChange(next);
  };
  return (
    <input
      id={id}
      className="lc-rf-input lc-rf-num"
      type="number"
      inputMode={integer ? 'numeric' : 'decimal'}
      min={min}
      max={max}
      step={step ?? (integer ? 1 : 'any')}
      value={text}
      aria-label={ariaLabel}
      disabled={disabled}
      onChange={(e) => {
        const v = e.target.value;
        setText(v);
        const n = Number(v);
        if (v.trim() !== '' && Number.isFinite(n) && (!integer || Number.isInteger(n)) && n >= min && n <= max) onChange(n);
      }}
      onBlur={commit}
    />
  );
}

/** Like NumberInput, but empty means "none" (null): time budgets, optional triggers, unlimited counts. */
export function OptionalNumberInput({
  id,
  value,
  min,
  max,
  onChange,
  placeholder,
  ariaLabel,
  disabled = false,
  integer = true,
  step,
}: {
  id?: string;
  value: number | null;
  min: number;
  max: number;
  onChange: (value: number | null) => void;
  placeholder: string;
  ariaLabel?: string;
  disabled?: boolean;
  /** false accepts decimals (e.g. an amount of money) */
  integer?: boolean;
  step?: number;
}) {
  const [text, setText] = useState(value === null ? '' : String(value));
  useEffect(() => setText(value === null ? '' : String(value)), [value]);
  const commit = () => {
    if (text.trim() === '') {
      if (value !== null) onChange(null);
      return;
    }
    const n = Number(text);
    const next = Number.isFinite(n) ? roundTo(Math.min(max, Math.max(min, n)), integer) : value;
    setText(next === null ? '' : String(next));
    if (next !== value) onChange(next);
  };
  return (
    <input
      id={id}
      className="lc-rf-input lc-rf-num"
      type="number"
      inputMode={integer ? 'numeric' : 'decimal'}
      min={min}
      max={max}
      step={step ?? (integer ? 1 : 'any')}
      value={text}
      placeholder={placeholder}
      aria-label={ariaLabel}
      disabled={disabled}
      onChange={(e) => {
        const v = e.target.value;
        setText(v);
        if (v.trim() === '') return;
        const n = Number(v);
        if ((integer ? Number.isInteger(n) : Number.isFinite(n)) && n >= min && n <= max) onChange(n);
      }}
      onBlur={commit}
    />
  );
}

/** Native select of installed models: tool-capable models first. `sameAsLabel` adds a leading "null" option. */
/**
 * One line under the builder picker: "fits GPU · est. 16.8 GB of 18.4 GB at 64K" or "won't fit at 64K — est. 25 GB
 * of 18.4 GB, runs partly on CPU" (shared/modelFit.ts). Nothing for cloud models or models of unknown size.
 */
export function ModelFitNote({ model, contextWindow }: { model: ModelInfo | null; contextWindow: number }) {
  const gpuMemoryGb = useApp((s) => s.gpuMemoryGb);
  if (!model || model.isCloud || !(model.sizeBytes > 0)) return null;
  const fit = modelFitsGpu(model, gpuMemoryGb, contextWindow);
  return (
    <p className={clsx('lc-rf-hint lc-rf-fit', fit.fits ? 'is-ok' : 'is-warn')} data-testid="model-fit" data-fits={fit.fits ? '1' : '0'}>
      {fit.reason}
      {gpuMemoryGb === null ? ` (GPU not measured — assuming ${fit.gpuMemoryGb} GB)` : ''}
    </p>
  );
}

export function ModelSelect({
  id,
  value,
  models,
  onChange,
  sameAsLabel,
  invalid,
  disabled = false,
}: {
  id: string;
  value: string | null;
  models: ModelInfo[];
  onChange: (value: string | null) => void;
  sameAsLabel?: string;
  invalid?: boolean;
  disabled?: boolean;
}) {
  const groups = useMemo(() => modelGroups(models), [models]);
  const installed = !value || models.some((m) => m.name === value);
  const meta = (m: ModelInfo) => [m.parameterSize, m.isCloud ? 'cloud' : null].filter(Boolean).join(' · ');
  return (
    <select
      id={id}
      className="lc-rf-select"
      value={value ?? ''}
      aria-invalid={invalid || undefined}
      disabled={disabled}
      onChange={(e) => onChange(e.target.value || null)}
    >
      {sameAsLabel !== undefined ? (
        <option value="">{sameAsLabel}</option>
      ) : (
        !value && (
          <option value="" disabled>
            {models.length === 0 ? 'No models found' : 'Choose a model'}
          </option>
        )
      )}
      {value && !installed && <option value={value}>{value} (not installed)</option>}
      {groups.tools.length > 0 && (
        <optgroup label="Native tool calling">
          {groups.tools.map((m) => (
            <option key={m.name} value={m.name}>
              {m.name}
              {meta(m) ? `  ·  ${meta(m)}` : ''}
            </option>
          ))}
        </optgroup>
      )}
      {groups.other.length > 0 && (
        <optgroup label="No native tool calling">
          {groups.other.map((m) => (
            <option key={m.name} value={m.name}>
              {m.name}
              {meta(m) ? `  ·  ${meta(m)}` : ''}
            </option>
          ))}
        </optgroup>
      )}
    </select>
  );
}
