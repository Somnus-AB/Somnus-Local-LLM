import { clsx } from 'clsx';
import { Plus, X } from 'lucide-react';
import type { BaseFact } from '../../../../shared/reinforce';
import { BASE_LIMITS, addBaseFact, editBaseFactText, factMark, removeBaseFact } from './baseLogic';

/** ✓ CONFIRMED / ? UNCONFIRMED chip of a base fact (§19). */
export function BaseFactMark({ fact, className }: { fact: Pick<BaseFact, 'verified' | 'evidencePath' | 'evidenceValue'>; className?: string }) {
  const mark = factMark(fact);
  return (
    <span className={clsx('lc-rl-fact-mark', fact.verified ? 'is-ok' : 'is-unsure', className)} title={mark.title} data-testid="fact-mark">
      <span aria-hidden="true">{mark.symbol}</span>
      {mark.label}
    </span>
  );
}

export interface BaseFactsEditorProps {
  facts: readonly BaseFact[];
  onChange: (facts: BaseFact[]) => void;
  disabled?: boolean;
}

/**
 * Base facts of a LIVE run (§19): one editable sentence per fact with its source and ✓ / ? mark. Edited or added rows
 * become the user's (source "you", unconfirmed); empty rows are dropped on save.
 */
export function BaseFactsEditor({ facts, onChange, disabled }: BaseFactsEditorProps) {
  const full = facts.length >= BASE_LIMITS.maxFacts;
  return (
    <div className="lc-rl-facts-editor">
      {facts.length === 0 ? (
        <p className="lc-rl-empty lc-rl-facts-empty">
          No base facts yet — the run looks them up in the project docs and the data at setup. Add your own any time.
        </p>
      ) : (
        <ol className="lc-rl-fact-list">
          {facts.map((fact, i) => (
            <li key={fact.id} className={clsx('lc-rl-fact-row', fact.verified ? 'is-verified' : 'is-unverified')}>
              <input
                className="lc-input lc-rl-fact-input"
                value={fact.text}
                maxLength={BASE_LIMITS.factChars}
                placeholder="e.g. One betting round lasts 300 s (5 minutes)."
                aria-label={`Base fact ${i + 1}`}
                disabled={disabled}
                onChange={(e) => onChange(editBaseFactText(facts, fact.id, e.target.value))}
              />
              <span className="lc-rl-fact-meta">
                <span className="lc-rl-fact-source" title={`Source: ${fact.source}`}>
                  {fact.source}
                </span>
                <BaseFactMark fact={fact} />
              </span>
              <button
                type="button"
                className="lc-icon-btn lc-rl-fact-remove"
                onClick={() => onChange(removeBaseFact(facts, fact.id))}
                aria-label={`Remove base fact ${i + 1}`}
                title="Remove fact"
                disabled={disabled}
              >
                <X size={14} aria-hidden="true" />
              </button>
            </li>
          ))}
        </ol>
      )}
      <div className="lc-rl-rule-actions">
        <button type="button" className="lc-btn lc-btn-mono lc-rl-add" onClick={() => onChange(addBaseFact(facts))} disabled={disabled || full}>
          <Plus size={12} aria-hidden="true" />
          Add fact
        </button>
        <span className="lc-rl-rule-count">
          {facts.length} / {BASE_LIMITS.maxFacts}
        </span>
      </div>
    </div>
  );
}
