import { clsx } from 'clsx';
import { Minus, Plus, X } from 'lucide-react';
import type { RewardRule } from '../../../../shared/reinforce';
import { DecimalInput } from './liveParts';
import { LIVE_LIMITS, addRule, liveFieldId, removeRule, rulesFormula, sanitizeRules, updateRule } from './liveLogic';
import { RULES_DERIVED_HINT, isDerivedRule } from './rulesLogic';

export interface RulesEditorProps {
  rules: RewardRule[];
  onChange: (rules: RewardRule[]) => void;
  issueFor?: (field: string) => string | null;
  disabled?: boolean;
  /** Text of the empty state (default: the "worked out at start" hint, §14.1) */
  emptyHint?: string;
}

const SLIDER = LIVE_LIMITS.weightSlider;

/** DERIVED tag of a rule the run worked out itself (§14.1). */
export function DerivedBadge({ className }: { className?: string }) {
  return (
    <span className={clsx('lc-rl-badge is-derived', className)} title="Worked out from the objective and the project">
      Derived
    </span>
  );
}

/**
 * + / − reward rule editor: sign toggle, plain-language description, "how it's measured" definition and weight per
 * rule. An empty list is fine — the run derives rules from the objective and the project (§14.1).
 */
export function RulesEditor({ rules, onChange, issueFor, disabled, emptyHint = RULES_DERIVED_HINT }: RulesEditorProps) {
  const plus = rules.filter((r) => r.sign === '+').length;
  const minus = rules.length - plus;
  const full = rules.length >= LIVE_LIMITS.maxRules;

  return (
    <div className="lc-rl-rules">
      {rules.length === 0 ? (
        <p className="lc-rl-empty lc-rl-rules-empty" data-testid="rules-empty">
          {emptyHint}
        </p>
      ) : (
        <ol className="lc-rl-rule-list">
          {rules.map((rule, i) => {
            const descError = issueFor?.(`rule:${rule.id}`) ?? null;
            const weightError = issueFor?.(`ruleWeight:${rule.id}`) ?? null;
            const sliderValue = Math.min(SLIDER.max, Math.max(SLIDER.min, rule.weight));
            const pct = ((sliderValue - SLIDER.min) / (SLIDER.max - SLIDER.min)) * 100;
            const n = i + 1;
            const derived = isDerivedRule(rule);
            return (
              <li
                key={rule.id}
                className={clsx(
                  'lc-rl-rule',
                  rule.sign === '-' ? 'is-neg' : 'is-pos',
                  derived && 'is-derived',
                  (descError || weightError) && 'is-invalid',
                )}
                data-source={rule.source ?? 'user'}
              >
                <div className="lc-rl-rule-sign" role="radiogroup" aria-label={`Rule ${n}: reward or penalty`}>
                  <button
                    type="button"
                    role="radio"
                    aria-checked={rule.sign === '+'}
                    className={clsx('lc-rl-sign is-plus', rule.sign === '+' && 'is-on')}
                    onClick={() => onChange(updateRule(rules, rule.id, { sign: '+' }))}
                    disabled={disabled}
                    title="Counts as + (adds to the reward)"
                  >
                    +
                  </button>
                  <button
                    type="button"
                    role="radio"
                    aria-checked={rule.sign === '-'}
                    className={clsx('lc-rl-sign is-minus', rule.sign === '-' && 'is-on')}
                    onClick={() => onChange(updateRule(rules, rule.id, { sign: '-' }))}
                    disabled={disabled}
                    title="Counts as − (subtracts from the reward)"
                  >
                    −
                  </button>
                </div>
                <div className="lc-rl-rule-main">
                  <div className="lc-rl-rule-top">
                    <span className="lc-rl-rule-id" title="Term name in the reward function">
                      {rule.id}
                    </span>
                    <input
                      id={liveFieldId(`rule:${rule.id}`)}
                      className="lc-input lc-rl-rule-desc"
                      value={rule.description}
                      maxLength={LIVE_LIMITS.ruleChars}
                      placeholder={
                        rule.sign === '+' ? 'e.g. the predicted direction was right' : 'e.g. the action lost money'
                      }
                      aria-label={`Rule ${n} description`}
                      aria-invalid={!!descError || undefined}
                      disabled={disabled}
                      onChange={(e) => onChange(updateRule(rules, rule.id, { description: e.target.value }))}
                    />
                    {derived && <DerivedBadge />}
                    <button
                      type="button"
                      className="lc-icon-btn lc-rl-rule-remove"
                      onClick={() => onChange(removeRule(rules, rule.id))}
                      aria-label={`Remove rule ${n}`}
                      title="Remove rule"
                      disabled={disabled}
                    >
                      <X size={14} aria-hidden="true" />
                    </button>
                  </div>
                  <div className="lc-rl-rule-def">
                    <label className="lc-rl-mini-label" htmlFor={liveFieldId(`ruleDef:${rule.id}`)}>
                      How it's measured
                    </label>
                    <input
                      id={liveFieldId(`ruleDef:${rule.id}`)}
                      className="lc-input lc-rl-rule-def-input"
                      value={rule.definition ?? ''}
                      maxLength={LIVE_LIMITS.ruleChars}
                      placeholder="e.g. change of account.equity between this step and the next settled one"
                      aria-label={`Rule ${n}: how it's measured`}
                      disabled={disabled}
                      onChange={(e) => onChange(updateRule(rules, rule.id, { definition: e.target.value }))}
                    />
                  </div>
                  <div className="lc-rl-rule-weight">
                    <span className="lc-rl-mini-label">Weight</span>
                    <input
                      type="range"
                      className="lc-rl-range"
                      min={SLIDER.min}
                      max={SLIDER.max}
                      step={SLIDER.step}
                      value={sliderValue}
                      aria-label={`Rule ${n} weight`}
                      disabled={disabled}
                      style={{ ['--lc-rl-pct' as string]: `${pct}%` }}
                      onChange={(e) => onChange(updateRule(rules, rule.id, { weight: Math.round(Number(e.target.value) * 10) / 10 }))}
                    />
                    <DecimalInput
                      id={liveFieldId(`ruleWeight:${rule.id}`)}
                      className="lc-rl-weight-num"
                      value={rule.weight}
                      min={LIVE_LIMITS.weight.min}
                      max={LIVE_LIMITS.weight.max}
                      ariaLabel={`Rule ${n} weight value`}
                      invalid={!!weightError}
                      disabled={disabled}
                      onChange={(v) => v !== null && onChange(updateRule(rules, rule.id, { weight: Math.round(v * 10) / 10 }))}
                    />
                  </div>
                  {(descError || weightError) && (
                    <p className="lc-rl-error" role="alert">
                      {descError ?? weightError}
                    </p>
                  )}
                </div>
              </li>
            );
          })}
        </ol>
      )}
      <div className="lc-rl-rule-actions">
        <button
          type="button"
          className="lc-btn lc-btn-mono lc-rl-add is-pos"
          onClick={() => onChange(addRule(rules, '+'))}
          disabled={disabled || full}
        >
          <Plus size={12} aria-hidden="true" />
          Add + rule
        </button>
        <button
          type="button"
          className="lc-btn lc-btn-mono lc-rl-add is-neg"
          onClick={() => onChange(addRule(rules, '-'))}
          disabled={disabled || full}
        >
          <Minus size={12} aria-hidden="true" />
          Add − rule
        </button>
        <span className="lc-rl-rule-count">
          {rules.length === 0 ? 'worked out at start' : `${plus} + · ${minus} −`}
        </span>
      </div>
      {rules.length > 0 && (
        <p className="lc-rl-formula" aria-label="Reward formula">
          {rulesFormula(sanitizeRules(rules))}
        </p>
      )}
    </div>
  );
}
