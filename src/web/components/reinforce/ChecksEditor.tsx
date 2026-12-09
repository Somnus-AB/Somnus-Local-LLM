import { clsx } from 'clsx';
import { Plus, X } from 'lucide-react';
import type { ReinforceCheck } from '../../../shared/protocol';
import {
  APP_URL_PLACEHOLDER,
  CHECK_KINDS,
  changeCheckKind,
  checkKindLabel,
  createCheck,
  type ConfigIssue,
} from './reinforceLogic';

export interface ChecksEditorProps {
  checks: ReinforceCheck[];
  onChange: (checks: ReinforceCheck[]) => void;
  issues: readonly ConfigIssue[];
  appUrl: string | null;
  error?: string | null;
}

export function checkInputId(checkId: string): string {
  return `lc-rf-check-${checkId}`;
}

/** Editable list of scoring checks (kind, label, command / URL / rubric, weight). */
export function ChecksEditor({ checks, onChange, issues, appUrl, error }: ChecksEditorProps) {
  const totalWeight = checks.reduce((n, c) => n + (Number.isFinite(c.weight) && c.weight > 0 ? c.weight : 0), 0);

  const update = (id: string, patch: Partial<ReinforceCheck>) =>
    onChange(checks.map((c) => (c.id === id ? { ...c, ...patch } : c)));

  const add = (kind: ReinforceCheck['kind']) => {
    const check = createCheck(kind);
    onChange([...checks, check]);
    window.requestAnimationFrame(() => {
      const el = document.getElementById(
        kind === 'command' ? `${checkInputId(check.id)}-command` : checkInputId(check.id),
      ) as HTMLInputElement | null;
      el?.focus();
      if (kind !== 'command') el?.select();
    });
  };

  return (
    <div className="lc-rf-checks">
      {checks.length === 0 ? (
        <div className={clsx('lc-rf-checks-empty', error && 'is-invalid')}>
          No checks yet. Use Suggest checks to derive them from the folder and goal, or add one below.
        </div>
      ) : (
        <ol className="lc-rf-check-list">
          {checks.map((check, i) => (
            <CheckRow
              key={check.id}
              check={check}
              index={i}
              share={totalWeight > 0 && check.weight > 0 ? check.weight / totalWeight : 0}
              issues={issues.filter((x) => x.field === `check:${check.id}`)}
              appUrl={appUrl}
              onUpdate={(patch) => update(check.id, patch)}
              onKind={(kind) => onChange(checks.map((c) => (c.id === check.id ? changeCheckKind(c, kind) : c)))}
              onRemove={() => onChange(checks.filter((c) => c.id !== check.id))}
            />
          ))}
        </ol>
      )}
      {error && (
        <p className="lc-rf-field-error" role="alert">
          {error}
        </p>
      )}
      <div className="lc-rf-check-add" id="lc-rf-checks-add" tabIndex={-1}>
        <span className="lc-rf-eyebrow">Add check</span>
        {CHECK_KINDS.map((kind) => (
          <button key={kind} type="button" className="lc-rf-btn lc-rf-btn-sm" onClick={() => add(kind)}>
            <Plus size={12} aria-hidden="true" />
            {checkKindLabel(kind)}
          </button>
        ))}
      </div>
    </div>
  );
}

const KIND_HINTS: Record<ReinforceCheck['kind'], string> = {
  command: 'Passes when the command exits with code 0 (timeout 5 min).',
  http: 'Requests the URL after the app started; passes on the expected status.',
  browser: 'Opens the page, reads console errors, takes a screenshot and scores it against the rubric.',
  judge: 'The judge model scores the changes, files and results against the rubric (0–100).',
};

function CheckRow({
  check,
  index,
  share,
  issues,
  appUrl,
  onUpdate,
  onKind,
  onRemove,
}: {
  check: ReinforceCheck;
  index: number;
  share: number;
  issues: readonly ConfigIssue[];
  appUrl: string | null;
  onUpdate: (patch: Partial<ReinforceCheck>) => void;
  onKind: (kind: ReinforceCheck['kind']) => void;
  onRemove: () => void;
}) {
  const base = checkInputId(check.id);
  const name = check.label.trim() || `check ${index + 1}`;
  const urlUsesApp = (check.url ?? '').includes(APP_URL_PLACEHOLDER);
  return (
    <li className={clsx('lc-rf-check', issues.length > 0 && 'is-invalid')} data-kind={check.kind}>
      <div className="lc-rf-check-top">
        <span className="lc-rf-check-n" aria-hidden="true">
          {String(index + 1).padStart(2, '0')}
        </span>
        <select
          className="lc-rf-select lc-rf-check-kind"
          value={check.kind}
          aria-label={`Kind of ${name}`}
          onChange={(e) => onKind(e.target.value as ReinforceCheck['kind'])}
        >
          {CHECK_KINDS.map((kind) => (
            <option key={kind} value={kind}>
              {checkKindLabel(kind)}
            </option>
          ))}
        </select>
        <input
          id={base}
          className="lc-rf-input lc-rf-check-label"
          value={check.label}
          placeholder="Label"
          aria-label={`Label of check ${index + 1}`}
          maxLength={120}
          onChange={(e) => onUpdate({ label: e.target.value })}
        />
        <label className="lc-rf-check-weight" title="Relative weight in the total score">
          <span>Weight</span>
          <input
            className="lc-rf-input lc-rf-num"
            type="number"
            min={0.1}
            max={100}
            step={0.5}
            value={Number.isFinite(check.weight) ? check.weight : ''}
            onChange={(e) => onUpdate({ weight: e.target.value === '' ? Number.NaN : Number(e.target.value) })}
          />
        </label>
        <span className="lc-rf-check-share" title="Share of the total score">
          {Math.round(share * 100)}%
        </span>
        <button
          type="button"
          className="lc-rf-icon-btn"
          onClick={onRemove}
          aria-label={`Remove ${name}`}
          title="Remove check"
        >
          <X size={14} aria-hidden="true" />
        </button>
      </div>

      <div className="lc-rf-check-fields">
        {check.kind === 'command' && (
          <div className="lc-rf-prefixed">
            <span aria-hidden="true">$</span>
            <input
              id={`${base}-command`}
              className="lc-rf-input lc-rf-mono"
              value={check.command ?? ''}
              placeholder="npm test"
              aria-label={`Command for ${name}`}
              spellCheck={false}
              autoComplete="off"
              onChange={(e) => onUpdate({ command: e.target.value })}
            />
          </div>
        )}
        {(check.kind === 'http' || check.kind === 'browser') && (
          <div className="lc-rf-check-url">
            <input
              className="lc-rf-input lc-rf-mono"
              value={check.url ?? ''}
              placeholder={`${APP_URL_PLACEHOLDER}/`}
              aria-label={`URL for ${name}`}
              spellCheck={false}
              autoComplete="off"
              onChange={(e) => onUpdate({ url: e.target.value })}
            />
            {check.kind === 'http' && (
              <label className="lc-rf-check-status">
                <span>Status</span>
                <input
                  className="lc-rf-input lc-rf-num"
                  type="number"
                  min={100}
                  max={599}
                  value={check.expectStatus ?? 200}
                  onChange={(e) =>
                    onUpdate({ expectStatus: e.target.value === '' ? undefined : Math.round(Number(e.target.value)) })
                  }
                />
              </label>
            )}
          </div>
        )}
        {(check.kind === 'browser' || check.kind === 'judge') && (
          <textarea
            className="lc-rf-textarea"
            rows={2}
            value={check.rubric ?? ''}
            placeholder={
              check.kind === 'browser'
                ? 'What should the page show and do? e.g. "Adding an item shows it in the list; no layout glitches."'
                : 'What does a perfect result look like?'
            }
            aria-label={`Rubric for ${name}`}
            onChange={(e) => onUpdate({ rubric: e.target.value })}
          />
        )}
        <p className="lc-rf-hint">
          {KIND_HINTS[check.kind]}
          {urlUsesApp && appUrl ? ` ${APP_URL_PLACEHOLDER} = ${appUrl}` : ''}
        </p>
      </div>
      {issues.map((issue) => (
        <p key={issue.message} className="lc-rf-field-error" role="alert">
          {issue.message}
        </p>
      ))}
    </li>
  );
}
