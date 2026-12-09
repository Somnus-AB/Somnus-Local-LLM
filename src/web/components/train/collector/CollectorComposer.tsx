import { useId, useMemo, useState, type KeyboardEvent } from 'react';
import { clsx } from 'clsx';
import type { DataCollector } from '../../../../shared/collector';
import type { DatasetInfo, DatasetKind } from '../../../../shared/training';
import { shortModelName } from '../../../lib/format';
import { useApp } from '../../../state/store';
import { useTraining } from '../../../state/trainingStore';
import { Field, OllamaModelSelect } from '../TrainUi';
import {
  DESCRIBE_EXAMPLES,
  DESCRIPTION_MAX,
  SCHEDULE_CHOICES,
  canSubmitCollectorDraft,
  collectorRequestFromDraft,
  emptyCollectorDraft,
  parseUrlList,
  validateCollectorDraft,
  type CollectorDraft,
} from './collectorLogic';

export interface CollectorComposerProps {
  /** Attach the collector to this existing dataset (its kind is fixed); otherwise a new dataset is created */
  dataset?: DatasetInfo | null;
  /** 'hero' — the big DATASETS composer; 'inline' — compact, inside a dataset */
  variant?: 'hero' | 'inline';
  onCreated?: (collector: DataCollector) => void;
  autoFocus?: boolean;
}

const KIND_TITLES: Record<DatasetKind, string> = {
  chat: 'Prompt → answer conversations (Specialize, LoRA)',
  preference: 'A prompt with a better and a worse answer (preference data)',
};

const STEPS = ['Plan sources', 'You approve', 'Agent builds a polite collector', 'Examples', 'Finds new data'];

/** "DESCRIBE THE DATA YOU WANT →" (SPEC-PHASE3.md §10.2): description + kind / starting URLs / schedule / models. */
export function CollectorComposer({ dataset = null, variant = 'hero', onCreated, autoFocus = false }: CollectorComposerProps) {
  const models = useApp((s) => s.models);
  const toolModels = useMemo(() => models.filter((m) => m.capabilities.tools), [models]);
  const [draft, setDraft] = useState<CollectorDraft>(() => emptyCollectorDraft(dataset?.kind ?? 'chat'));
  const [panel, setPanel] = useState<'urls' | 'models' | null>(null);
  const [busy, setBusy] = useState(false);
  const [showErrors, setShowErrors] = useState(false);
  const ids = { input: useId(), urls: useId(), builder: useId(), teacher: useId() };

  const kind = dataset?.kind ?? draft.datasetKind;
  const effective: CollectorDraft = { ...draft, datasetKind: kind };
  const errors = validateCollectorDraft(effective);
  const urlCount = parseUrlList(draft.urlsText).urls.length;
  const canSubmit = canSubmitCollectorDraft(effective) && !busy;
  const patch = (p: Partial<CollectorDraft>) => setDraft((d) => ({ ...d, ...p }));
  const togglePanel = (p: 'urls' | 'models') => setPanel((cur) => (cur === p ? null : p));

  const submit = async () => {
    setShowErrors(true);
    if (busy || !canSubmitCollectorDraft(effective)) return;
    setBusy(true);
    try {
      const created = await useTraining.getState().createCollector(collectorRequestFromDraft(effective, dataset?.id ?? null));
      if (created) {
        setDraft(emptyCollectorDraft(kind));
        setPanel(null);
        setShowErrors(false);
        onCreated?.(created);
      }
    } finally {
      setBusy(false);
    }
  };

  const onKeyDown = (e: KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === 'Enter' && !e.shiftKey && !e.nativeEvent.isComposing) {
      e.preventDefault();
      void submit();
    }
  };

  const modelsSummary =
    draft.builderModel || draft.teacherModel
      ? `${draft.builderModel ? shortModelName(draft.builderModel) : 'auto'} / ${draft.teacherModel ? shortModelName(draft.teacherModel) : 'auto'}`
      : 'Auto';

  return (
    <form
      className={clsx('lc-tr-describe', variant === 'inline' && 'is-inline')}
      onSubmit={(e) => {
        e.preventDefault();
        void submit();
      }}
      aria-busy={busy}
    >
      <label htmlFor={ids.input} className="lc-tr-describe-label">
        <span>{dataset ? 'Describe more data for this dataset' : 'Describe the data you want'}</span>
        <span className="lc-tr-describe-arrow" aria-hidden="true">
          →
        </span>
      </label>
      <textarea
        id={ids.input}
        className="lc-tr-describe-input"
        rows={variant === 'hero' ? 3 : 2}
        value={draft.description}
        maxLength={DESCRIPTION_MAX + 200}
        onChange={(e) => patch({ description: e.target.value })}
        onKeyDown={onKeyDown}
        placeholder={
          variant === 'hero'
            ? 'e.g. Swedish news headlines with summaries, updated daily — or — PostgreSQL questions and expert answers'
            : 'What else should be collected into this dataset?'
        }
        autoFocus={autoFocus}
        spellCheck
      />
      {variant === 'hero' && !draft.description.trim() && (
        <div className="lc-tr-describe-examples">
          <span className="lc-tr-describe-try">Try</span>
          {DESCRIBE_EXAMPLES.map((example) => (
            <button key={example} type="button" className="lc-tr-describe-example" onClick={() => patch({ description: example })}>
              {example}
            </button>
          ))}
        </div>
      )}

      <div className="lc-tr-describe-bar">
        <div className="lc-tr-describe-opts">
          <div className="lc-tr-optgroup" role="radiogroup" aria-label="Dataset kind">
            <span className="lc-tr-optgroup-label">Kind</span>
            {(['chat', 'preference'] as const).map((k) => (
              <button
                key={k}
                type="button"
                role="radio"
                aria-checked={kind === k}
                className={clsx('lc-tr-optchip', kind === k && 'is-active')}
                onClick={() => patch({ datasetKind: k })}
                disabled={!!dataset && kind !== k}
                title={dataset ? `This dataset holds ${dataset.kind} examples` : KIND_TITLES[k]}
              >
                {k}
              </button>
            ))}
          </div>
          <button
            type="button"
            className={clsx('lc-tr-optchip', urlCount > 0 && 'is-set', panel === 'urls' && 'is-open')}
            aria-expanded={panel === 'urls'}
            onClick={() => togglePanel('urls')}
            title="Optional pages or feeds the planner should start from"
          >
            Start URLs{urlCount > 0 ? ` · ${urlCount}` : ''}
            <span className="lc-tr-optchip-caret" aria-hidden="true">
              {panel === 'urls' ? '−' : '+'}
            </span>
          </button>
          <div className="lc-tr-optgroup" role="radiogroup" aria-label="Find new data every">
            <span className="lc-tr-optgroup-label">Find new data every</span>
            {SCHEDULE_CHOICES.map((c) => (
              <button
                key={c.label}
                type="button"
                role="radio"
                aria-checked={draft.everyHours === c.value}
                className={clsx('lc-tr-optchip', draft.everyHours === c.value && 'is-active')}
                onClick={() => patch({ everyHours: c.value })}
              >
                {c.label}
              </button>
            ))}
          </div>
          <button
            type="button"
            className={clsx('lc-tr-optchip', (draft.builderModel || draft.teacherModel) && 'is-set', panel === 'models' && 'is-open')}
            aria-expanded={panel === 'models'}
            onClick={() => togglePanel('models')}
            title="Builder writes the collector program; teacher plans sources and writes the examples"
          >
            Models · {modelsSummary}
            <span className="lc-tr-optchip-caret" aria-hidden="true">
              {panel === 'models' ? '−' : '+'}
            </span>
          </button>
        </div>
        <button type="submit" className="lc-btn lc-btn-primary lc-tr-arrowbtn lc-tr-describe-submit" disabled={!canSubmit}>
          {busy ? 'Planning…' : 'Plan collector →'}
        </button>
      </div>

      {panel === 'urls' && (
        <div className="lc-tr-describe-panel">
          <Field
            label="Starting URLs (optional)"
            htmlFor={ids.urls}
            hint="One per line. The planner looks at these first. Public pages only — no logins, paywalls or personal data."
          >
            <textarea
              id={ids.urls}
              className="lc-input lc-mono"
              rows={3}
              value={draft.urlsText}
              onChange={(e) => patch({ urlsText: e.target.value })}
              onBlur={() => setShowErrors(true)}
              placeholder={'https://www.postgresql.org/docs/current/\nhttps://news.example.se/rss'}
              spellCheck={false}
            />
          </Field>
        </div>
      )}
      {panel === 'models' && (
        <div className="lc-tr-describe-panel lc-tr-describe-models">
          <Field label="Builder model" htmlFor={ids.builder} help="Writes and test-runs the collector program in a hidden code session — it needs tool calling.">
            <OllamaModelSelect
              id={ids.builder}
              value={draft.builderModel}
              onChange={(v) => patch({ builderModel: v })}
              models={toolModels}
              allowEmpty
              emptyLabel="Auto (default code model)"
            />
          </Field>
          <Field label="Teacher model" htmlFor={ids.teacher} help="Plans the sources and turns every new raw item into training examples.">
            <OllamaModelSelect
              id={ids.teacher}
              value={draft.teacherModel}
              onChange={(v) => patch({ teacherModel: v })}
              models={models}
              allowEmpty
              emptyLabel="Auto (suggested teacher)"
            />
          </Field>
        </div>
      )}

      {showErrors && errors.length > 0 && (
        <ul className="lc-tr-errors">
          {errors.map((e) => (
            <li key={e}>{e}</li>
          ))}
        </ul>
      )}

      {variant === 'hero' && (
        <ol className="lc-tr-describe-steps" aria-label="What happens">
          {STEPS.map((step, i) => (
            <li key={step}>
              <span className="lc-tr-describe-step-index">{String(i + 1).padStart(2, '0')}</span>
              {step}
            </li>
          ))}
        </ol>
      )}
    </form>
  );
}
