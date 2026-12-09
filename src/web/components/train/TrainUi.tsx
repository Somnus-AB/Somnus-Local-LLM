import { useCallback, useEffect, useId, useLayoutEffect, useMemo, useRef, useState, type ReactNode } from 'react';
import { clsx } from 'clsx';
import { ArrowUp, Folder, HardDrive, LoaderCircle } from 'lucide-react';
import type { BrowseResult, ModelInfo } from '../../../shared/protocol';
import { api } from '../../api/rest';
import { errorMessage } from '../../lib/format';
import { useApp } from '../../state/store';
import { Modal } from '../common/Modal';
import { Popover } from '../common/Popover';
import { cleanLogText, parseNumberInput, type StatusTone } from './trainLogic';

/** Small Somnus-styled building blocks shared by the Train section. */

export function useNow(intervalMs: number, enabled = true): number {
  const [now, setNow] = useState(() => Date.now());
  useEffect(() => {
    if (!enabled) return;
    setNow(Date.now());
    const timer = window.setInterval(() => setNow(Date.now()), intervalMs);
    return () => window.clearInterval(timer);
  }, [intervalMs, enabled]);
  return now;
}

export function StatusChip({
  tone,
  children,
  title,
}: {
  tone: StatusTone | 'warning';
  children: ReactNode;
  title?: string;
}) {
  return (
    <span className="lc-tr-chip" data-tone={tone} title={title}>
      <span className="lc-tr-chip-dot" aria-hidden="true" />
      {children}
    </span>
  );
}

export function ProgressBar({ value, label, thin = false }: { value: number | null; label?: string; thin?: boolean }) {
  const pct = value === null ? null : Math.round(Math.min(1, Math.max(0, value)) * 1000) / 10;
  return (
    <div
      className={clsx('lc-tr-progress', thin && 'is-thin', pct === null && 'is-indeterminate')}
      role="progressbar"
      aria-valuemin={0}
      aria-valuemax={100}
      aria-valuenow={pct ?? undefined}
      aria-label={label}
    >
      <span className="lc-tr-progress-fill" style={pct === null ? undefined : { width: `${pct}%` }} />
    </div>
  );
}

export function ConfirmModal({
  open,
  title,
  message,
  confirmLabel = 'Confirm',
  danger = false,
  onConfirm,
  onCancel,
}: {
  open: boolean;
  title: string;
  message: ReactNode;
  confirmLabel?: string;
  danger?: boolean;
  onConfirm: () => void | Promise<void>;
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
        <>
          <button type="button" className="lc-btn lc-btn-ghost" onClick={onCancel}>
            Cancel
          </button>
          <button
            type="button"
            className={clsx('lc-btn', danger ? 'lc-btn-danger-solid' : 'lc-btn-primary')}
            onClick={() => void confirm()}
            disabled={busy}
            autoFocus
          >
            {busy && <LoaderCircle size={14} className="lc-spin" aria-hidden />}
            {confirmLabel}
          </button>
        </>
      }
    >
      <div className="lc-tr-confirm">{message}</div>
    </Modal>
  );
}

export function LogConsole({
  text,
  label = 'Log',
  emptyText = 'No output yet.',
  height = 280,
  live = false,
}: {
  text: string;
  label?: string;
  emptyText?: string;
  height?: number;
  live?: boolean;
}) {
  const ref = useRef<HTMLPreElement>(null);
  const stick = useRef(true);
  const [showJump, setShowJump] = useState(false);
  const [copied, setCopied] = useState(false);
  const clean = useMemo(() => cleanLogText(text), [text]);

  useLayoutEffect(() => {
    const el = ref.current;
    if (el && stick.current) el.scrollTop = el.scrollHeight;
  }, [clean]);

  useEffect(() => {
    if (!copied) return;
    const timer = window.setTimeout(() => setCopied(false), 1500);
    return () => window.clearTimeout(timer);
  }, [copied]);

  const onScroll = () => {
    const el = ref.current;
    if (!el) return;
    const atBottom = el.scrollHeight - el.scrollTop - el.clientHeight < 24;
    stick.current = atBottom;
    setShowJump(!atBottom);
  };

  const copy = async () => {
    try {
      await navigator.clipboard.writeText(clean);
      setCopied(true);
    } catch {
      useApp.getState().addToast('error', "Couldn't copy to the clipboard.");
    }
  };

  return (
    <div className="lc-tr-console" data-live={live || undefined}>
      <div className="lc-tr-console-head">
        <span className="lc-hud-label">{label}</span>
        {live && <span className="lc-tr-live">Live</span>}
        <span className="lc-tr-spacer" />
        <button type="button" className="lc-tr-textbtn" onClick={() => void copy()} disabled={!clean}>
          {copied ? 'Copied' : 'Copy'}
        </button>
      </div>
      <pre ref={ref} className="lc-tr-console-body" style={{ height }} onScroll={onScroll} tabIndex={0}>
        {clean || <span className="lc-tr-muted">{emptyText}</span>}
      </pre>
      {showJump && (
        <button
          type="button"
          className="lc-tr-console-jump"
          onClick={() => {
            const el = ref.current;
            if (!el) return;
            stick.current = true;
            el.scrollTop = el.scrollHeight;
            setShowJump(false);
          }}
        >
          Jump to latest ↓
        </button>
      )}
    </div>
  );
}

export function HelpTip({ text, label = 'Why?' }: { text: string; label?: string }) {
  const [open, setOpen] = useState(false);
  return (
    <span className="lc-tr-help" data-open={open || undefined}>
      <button
        type="button"
        className="lc-tr-help-btn"
        aria-label={`${label} ${text}`}
        aria-expanded={open}
        onClick={() => setOpen((o) => !o)}
        onBlur={() => setOpen(false)}
        onKeyDown={(e) => {
          if (e.key === 'Escape' && open) {
            e.stopPropagation();
            setOpen(false);
          }
        }}
      >
        ?
      </button>
      <span role="tooltip" className="lc-tr-help-pop">
        {text}
      </span>
    </span>
  );
}

export function Field({
  label,
  htmlFor,
  help,
  hint,
  error,
  className,
  children,
}: {
  label: string;
  htmlFor?: string;
  help?: string;
  hint?: ReactNode;
  error?: string | null;
  className?: string;
  children: ReactNode;
}) {
  return (
    <div className={clsx('lc-tr-field', className)}>
      <div className="lc-tr-field-label">
        {htmlFor ? (
          <label htmlFor={htmlFor} className="lc-eyebrow">
            {label}
          </label>
        ) : (
          <span className="lc-eyebrow">{label}</span>
        )}
        {help && <HelpTip text={help} />}
      </div>
      {children}
      {hint && <div className="lc-tr-field-hint">{hint}</div>}
      {error && <div className="lc-tr-field-error">{error}</div>}
    </div>
  );
}

export function NumberField({
  label,
  value,
  onChange,
  min,
  max,
  integer,
  help,
  hint,
  format,
  className,
}: {
  label: string;
  value: number;
  onChange: (v: number) => void;
  min: number;
  max: number;
  integer: boolean;
  help?: string;
  hint?: ReactNode;
  format?: (v: number) => string;
  className?: string;
}) {
  const id = useId();
  const show = useCallback((v: number) => (format ? format(v) : String(v)), [format]);
  const [text, setText] = useState(() => show(value));
  const committed = useRef(value);

  useEffect(() => {
    if (value !== committed.current) {
      committed.current = value;
      setText(show(value));
    }
  }, [value, show]);

  const parsed = parseNumberInput(text);
  const invalid = parsed === null || (integer && !Number.isInteger(parsed)) || parsed < min || parsed > max;
  const range = `${format ? format(min) : min}–${format ? format(max) : max}`;

  return (
    <Field
      label={label}
      htmlFor={id}
      help={help}
      hint={hint}
      error={invalid ? `${integer ? 'Whole number' : 'Number'} between ${range}` : null}
      className={className}
    >
      <input
        id={id}
        className={clsx('lc-input lc-mono lc-tr-number', invalid && 'is-invalid')}
        inputMode="decimal"
        value={text}
        spellCheck={false}
        onChange={(e) => {
          const next = e.target.value;
          setText(next);
          const n = parseNumberInput(next);
          if (n !== null && (!integer || Number.isInteger(n)) && n >= min && n <= max && n !== committed.current) {
            committed.current = n;
            onChange(n);
          }
        }}
        onBlur={() => {
          if (!invalid) setText(show(committed.current));
        }}
      />
    </Field>
  );
}

export function Toggle({
  checked,
  onChange,
  label,
  description,
  disabled = false,
}: {
  checked: boolean;
  onChange: (checked: boolean) => void;
  label: ReactNode;
  description?: ReactNode;
  disabled?: boolean;
}) {
  return (
    <label className={clsx('lc-tr-toggle', checked && 'is-on', disabled && 'is-disabled')}>
      <input type="checkbox" checked={checked} disabled={disabled} onChange={(e) => onChange(e.target.checked)} />
      <span className="lc-tr-toggle-box" aria-hidden="true" />
      <span className="lc-tr-toggle-text">
        <span className="lc-tr-toggle-label">{label}</span>
        {description && <span className="lc-tr-toggle-desc">{description}</span>}
      </span>
    </label>
  );
}

export function TabStrip<T extends string>({
  tabs,
  value,
  onChange,
  label,
  className,
}: {
  tabs: { id: T; label: string; count?: number | null; disabled?: boolean }[];
  value: T;
  onChange: (id: T) => void;
  label: string;
  className?: string;
}) {
  return (
    <div className={clsx('lc-tr-tabs', className)} role="tablist" aria-label={label}>
      {tabs.map((t) => (
        <button
          key={t.id}
          type="button"
          role="tab"
          aria-selected={t.id === value}
          className={clsx('lc-tr-tab', t.id === value && 'is-active')}
          onClick={() => onChange(t.id)}
          disabled={t.disabled}
        >
          {t.label}
          {t.count !== undefined && t.count !== null && <span className="lc-tr-tab-count">{t.count}</span>}
        </button>
      ))}
    </div>
  );
}

export function OllamaModelSelect({
  id,
  value,
  onChange,
  models,
  placeholder = 'Choose a model',
  allowEmpty = false,
  emptyLabel = 'None',
  disabled = false,
}: {
  id?: string;
  value: string;
  onChange: (name: string) => void;
  models: ModelInfo[];
  placeholder?: string;
  allowEmpty?: boolean;
  emptyLabel?: string;
  disabled?: boolean;
}) {
  const usable = useMemo(() => models.filter((m) => m.capabilities.completion), [models]);
  const local = usable.filter((m) => !m.isCloud);
  const cloud = usable.filter((m) => m.isCloud);
  const missing = !!value && !usable.some((m) => m.name === value);
  return (
    <select
      id={id}
      className="lc-input lc-select lc-tr-select"
      value={value}
      onChange={(e) => onChange(e.target.value)}
      disabled={disabled}
    >
      {allowEmpty ? (
        <option value="">{emptyLabel}</option>
      ) : (
        !value && (
          <option value="" disabled>
            {usable.length === 0 ? 'No Ollama models found' : placeholder}
          </option>
        )
      )}
      {missing && <option value={value}>{value} (not installed)</option>}
      {local.length > 0 && (
        <optgroup label="Local">
          {local.map((m) => (
            <option key={m.name} value={m.name}>
              {m.name}
              {m.parameterSize ? ` · ${m.parameterSize}` : ''}
            </option>
          ))}
        </optgroup>
      )}
      {cloud.length > 0 && (
        <optgroup label="Cloud">
          {cloud.map((m) => (
            <option key={m.name} value={m.name}>
              {m.name}
            </option>
          ))}
        </optgroup>
      )}
    </select>
  );
}

export function FolderInput({
  id,
  value,
  onChange,
  placeholder = 'C:\\Users\\you\\docs',
}: {
  id?: string;
  value: string;
  onChange: (path: string) => void;
  placeholder?: string;
}) {
  const anchorRef = useRef<HTMLButtonElement>(null);
  const [open, setOpen] = useState(false);
  const close = useCallback(() => setOpen(false), []);
  const desktop = typeof window !== 'undefined' ? window.localClaudeDesktop : undefined;

  const browse = async () => {
    if (desktop) {
      try {
        const picked = await desktop.pickFolder();
        if (picked) onChange(picked);
      } catch (err) {
        useApp.getState().addToast('error', `Couldn't open the folder dialog: ${errorMessage(err)}`);
      }
      return;
    }
    setOpen((o) => !o);
  };

  return (
    <div className="lc-tr-folder">
      <input
        id={id}
        className="lc-input lc-mono"
        value={value}
        onChange={(e) => onChange(e.target.value)}
        placeholder={placeholder}
        spellCheck={false}
        autoComplete="off"
      />
      <button ref={anchorRef} type="button" className="lc-btn" onClick={() => void browse()} aria-expanded={open}>
        Browse
      </button>
      <Popover open={open} onClose={close} anchorRef={anchorRef} placement="bottom-end" className="lc-tr-folder-pop">
        <FolderBrowser
          start={value.trim() || undefined}
          onPick={(path) => {
            onChange(path);
            setOpen(false);
          }}
        />
      </Popover>
    </div>
  );
}

function FolderBrowser({ start, onPick }: { start?: string; onPick: (path: string) => void }) {
  const [listing, setListing] = useState<BrowseResult | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const requestRef = useRef(0);

  const go = useCallback(async (path?: string, fallbackHome = false) => {
    const request = ++requestRef.current;
    setLoading(true);
    setError(null);
    try {
      const result = await api.browse(path);
      if (request === requestRef.current) setListing(result);
    } catch (err) {
      if (request !== requestRef.current) return;
      if (fallbackHome && path !== undefined) {
        void go(undefined, false);
        return;
      }
      setError(errorMessage(err));
    } finally {
      if (request === requestRef.current) setLoading(false);
    }
  }, []);

  useEffect(() => {
    void go(start, true);
    // Only the initial location comes from the input; navigation afterwards is user-driven.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [go]);

  const rootsView = listing?.path === '';
  const dirs = listing
    ? rootsView && listing.entries.length === 0
      ? listing.roots.map((r) => ({ name: r, path: r }))
      : listing.entries.filter((e) => e.isDirectory)
    : [];

  return (
    <div className="lc-tr-fb">
      <div className="lc-tr-fb-head">
        <button
          type="button"
          className="lc-icon-btn lc-icon-btn-sm"
          onClick={() => listing && listing.parent !== null && void go(listing.parent)}
          disabled={!listing || listing.parent === null || loading}
          aria-label="Up one level"
          title="Up one level"
        >
          <ArrowUp size={14} />
        </button>
        <span className="lc-tr-fb-path lc-mono" title={listing?.path || undefined}>
          {listing ? listing.path || 'This PC' : 'Loading…'}
        </span>
        {loading && <LoaderCircle size={13} className="lc-spin" aria-hidden />}
      </div>
      <div className="lc-tr-fb-list" role="listbox" aria-label="Folders">
        {error ? (
          <div className="lc-tr-fb-empty is-error">{error}</div>
        ) : dirs.length === 0 ? (
          <div className="lc-tr-fb-empty">{listing ? 'No subfolders' : ''}</div>
        ) : (
          dirs.map((d) => (
            <button key={d.path} type="button" className="lc-tr-fb-row" onClick={() => void go(d.path)} title={d.path}>
              {rootsView ? <HardDrive size={13} aria-hidden /> : <Folder size={13} aria-hidden />}
              <span>{d.name}</span>
            </button>
          ))
        )}
      </div>
      <div className="lc-tr-fb-foot">
        <button
          type="button"
          className="lc-btn lc-btn-primary lc-btn-sm"
          disabled={!listing?.path}
          onClick={() => listing?.path && onPick(listing.path)}
        >
          Use this folder →
        </button>
      </div>
    </div>
  );
}

export function EmptyNote({ children, action }: { children: ReactNode; action?: ReactNode }) {
  return (
    <div className="lc-tr-emptynote">
      <span>{children}</span>
      {action}
    </div>
  );
}

export function Stat({ label, value, title }: { label: string; value: ReactNode; title?: string }) {
  return (
    <div className="lc-tr-stat" title={title}>
      <span className="lc-tr-stat-label">{label}</span>
      <span className="lc-tr-stat-value">{value}</span>
    </div>
  );
}
