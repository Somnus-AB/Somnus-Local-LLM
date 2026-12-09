import { useMemo } from 'react';
import { clsx } from 'clsx';
import { Plus, Trash2 } from 'lucide-react';
import type { EnvironmentProcessSpec } from '../../../../shared/reinforce';
import { Field, NumberInput, Toggle } from '../formParts';
import { ENV_LIMITS, newEnvironmentSpec, validateEnvironmentSpecs, type EnvField } from './environmentLogic';

/**
 * SETTINGS → Environment: list editor for the run's managed environment processes (§11.2). Values are kept as typed;
 * SAVE normalizes and validates them (threadLogic.normalizeEditedConfig / editIssues).
 */
export function EnvironmentEditor({
  specs,
  onChange,
  disabled = false,
  idPrefix,
}: {
  specs: readonly EnvironmentProcessSpec[];
  onChange: (next: EnvironmentProcessSpec[]) => void;
  disabled?: boolean;
  idPrefix: string;
}) {
  const issues = useMemo(() => validateEnvironmentSpecs(specs), [specs]);
  const issueFor = (index: number, field: EnvField) => issues.find((x) => x.index === index && x.field === field)?.message ?? null;
  const update = (index: number, patch: Partial<EnvironmentProcessSpec>) =>
    onChange(specs.map((s, i) => (i === index ? { ...s, ...patch } : s)));

  return (
    <div className="lc-rf-envedit-list">
      {specs.length === 0 && (
        <p className="lc-rf-hint">
          No managed processes. Add the program the run depends on, e.g. <code>npm start</code> for a local server on
          http://127.0.0.1:8787.
        </p>
      )}
      {specs.map((spec, index) => {
        const id = (field: string) => `${idPrefix}-${index}-${field}`;
        return (
          <fieldset key={spec.id} className="lc-rf-envedit" disabled={disabled}>
            <legend className="lc-rf-envedit-head">
              <span className="lc-rf-envedit-n">{String(index + 1).padStart(2, '0')}</span>
              <span className="lc-rf-envedit-title">{spec.name.trim() || 'Unnamed process'}</span>
              <button
                type="button"
                className="lc-rf-icon-btn"
                onClick={() => onChange(specs.filter((_, i) => i !== index))}
                aria-label={`Remove ${spec.name.trim() || 'process'}`}
                title="Remove"
              >
                <Trash2 size={13} aria-hidden="true" />
              </button>
            </legend>
            <div className="lc-rf-grid lc-rf-grid-2">
              <Field label="Name" htmlFor={id('name')} error={issueFor(index, 'name')}>
                <input
                  id={id('name')}
                  className="lc-rf-input"
                  value={spec.name}
                  maxLength={ENV_LIMITS.nameChars}
                  placeholder="desk"
                  autoComplete="off"
                  aria-invalid={!!issueFor(index, 'name') || undefined}
                  onChange={(e) => update(index, { name: e.target.value })}
                />
              </Field>
              <Field label="Working folder" htmlFor={id('cwd')} hint="Relative to the project folder" optional error={issueFor(index, 'cwd')}>
                <input
                  id={id('cwd')}
                  className="lc-rf-input lc-rf-mono"
                  value={spec.cwd ?? ''}
                  placeholder="project folder"
                  spellCheck={false}
                  autoComplete="off"
                  aria-invalid={!!issueFor(index, 'cwd') || undefined}
                  onChange={(e) => update(index, { cwd: e.target.value || null })}
                />
              </Field>
            </div>
            <div className="lc-rf-grid lc-rf-grid-2">
              <Field label="Command" htmlFor={id('command')} error={issueFor(index, 'command')}>
                <input
                  id={id('command')}
                  className="lc-rf-input lc-rf-mono"
                  value={spec.command}
                  placeholder="npm start"
                  spellCheck={false}
                  autoComplete="off"
                  aria-invalid={!!issueFor(index, 'command') || undefined}
                  onChange={(e) => update(index, { command: e.target.value })}
                />
              </Field>
              <Field label="Build command" htmlFor={id('buildCommand')} optional hint="Runs before a restart when its code changed">
                <input
                  id={id('buildCommand')}
                  className="lc-rf-input lc-rf-mono"
                  value={spec.buildCommand ?? ''}
                  placeholder="npm run build"
                  spellCheck={false}
                  autoComplete="off"
                  onChange={(e) => update(index, { buildCommand: e.target.value || null })}
                />
              </Field>
            </div>
            <div className="lc-rf-grid lc-rf-grid-2">
              <Field
                label="Ready URL"
                htmlFor={id('readyUrl')}
                optional
                hint="Ready when it answers with HTTP < 500"
                error={issueFor(index, 'readyUrl')}
              >
                <input
                  id={id('readyUrl')}
                  className="lc-rf-input lc-rf-mono"
                  value={spec.readyUrl ?? ''}
                  placeholder="http://127.0.0.1:8787"
                  spellCheck={false}
                  autoComplete="off"
                  aria-invalid={!!issueFor(index, 'readyUrl') || undefined}
                  onChange={(e) => update(index, { readyUrl: e.target.value || null })}
                />
              </Field>
              <Field label="Ready when output contains" htmlFor={id('readyPattern')} optional hint="Text or regex">
                <input
                  id={id('readyPattern')}
                  className="lc-rf-input lc-rf-mono"
                  value={spec.readyPattern ?? ''}
                  placeholder="listening on"
                  spellCheck={false}
                  autoComplete="off"
                  onChange={(e) => update(index, { readyPattern: e.target.value || null })}
                />
              </Field>
              <Field label="Ready timeout (s)" htmlFor={id('readyTimeoutSeconds')} error={issueFor(index, 'readyTimeoutSeconds')}>
                <NumberInput
                  id={id('readyTimeoutSeconds')}
                  value={spec.readyTimeoutSeconds}
                  min={ENV_LIMITS.readyTimeoutSeconds.min}
                  max={ENV_LIMITS.readyTimeoutSeconds.max}
                  disabled={disabled}
                  onChange={(v) => update(index, { readyTimeoutSeconds: v })}
                />
              </Field>
            </div>
            <div className="lc-rf-envedit-toggles">
              <div className="lc-rf-toggle-row">
                <Toggle
                  id={id('restartOnExit')}
                  checked={spec.restartOnExit}
                  onChange={(v) => update(index, { restartOnExit: v })}
                  label="Restart on exit"
                  disabled={disabled}
                />
                <div>
                  <span className="lc-rf-toggle-title">Restart on exit</span>
                  <p className="lc-rf-hint">Restart it (with backoff) when it exits while the run is active.</p>
                </div>
              </div>
              <div className="lc-rf-toggle-row">
                <Toggle
                  id={id('keepRunningWhenPaused')}
                  checked={spec.keepRunningWhenPaused}
                  onChange={(v) => update(index, { keepRunningWhenPaused: v })}
                  label="Keep running when paused"
                  disabled={disabled}
                />
                <div>
                  <span className="lc-rf-toggle-title">Keep running when paused</span>
                  <p className="lc-rf-hint">Leave it up while the run is paused.</p>
                </div>
              </div>
              <div className="lc-rf-toggle-row">
                <Toggle
                  id={id('hotReload')}
                  checked={spec.hotReload === true}
                  onChange={(v) => update(index, { hotReload: v })}
                  label="Hot reload"
                  disabled={disabled}
                />
                <div>
                  <span className="lc-rf-toggle-title">Hot reload</span>
                  <p className="lc-rf-hint">Reloads code by itself — never restart for code changes.</p>
                </div>
              </div>
            </div>
          </fieldset>
        );
      })}
      <button
        type="button"
        className={clsx('lc-rf-btn lc-rf-btn-sm', 'lc-rf-envedit-add')}
        disabled={disabled}
        onClick={() => onChange([...specs, newEnvironmentSpec(specs)])}
      >
        <Plus size={12} aria-hidden="true" />
        Add process
      </button>
    </div>
  );
}
