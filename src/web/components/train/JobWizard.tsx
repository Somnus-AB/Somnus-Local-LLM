import { useEffect, useId, useMemo, useState, type ReactNode } from 'react';
import { clsx } from 'clsx';
import type { DatasetInfo } from '../../../shared/training';
import { formatTokens } from '../../lib/format';
import { useApp } from '../../state/store';
import { useTraining } from '../../state/trainingStore';
import BaseModelPicker, { FitBadge } from './BaseModelPicker';
import { EmptyNote, Field, FolderInput, NumberField, OllamaModelSelect, StatusChip, Toggle } from './TrainUi';
import {
  ALGORITHMS,
  HYPER_FIELDS,
  METHODS,
  QUANTIZATIONS,
  RL_FIELDS,
  adjacentStep,
  applyAutoDefaults,
  baseModelLabel,
  changeWizardMethod,
  createWizardDraft,
  defaultHyper,
  defaultRlConfig,
  draftToConfig,
  estimateDuration,
  findBaseOption,
  formatLearningRate,
  formatMinutesRange,
  formatParamsB,
  isAutoBase,
  methodInfo,
  objectiveFromInput,
  objectiveTopic,
  optionFit,
  resolveAutoBase,
  rlPlan,
  sanitizeModelName,
  setDraftBase,
  setDraftObjective,
  suggestModelName,
  validateModelName,
  validateWizardStep,
  vramFit,
  wizardSteps,
  wizardWarnings,
  type RlPlan,
  type WizardContext,
  type WizardDraft,
} from './trainLogic';

/** New-job wizard (SPEC-PHASE3.md §5.3 JOBS, §9.2 automatic "Become the best at …"). */
export default function JobWizard() {
  const wizard = useTraining((s) => s.wizard);
  const datasets = useTraining((s) => s.datasets);
  const env = useTraining((s) => s.env);
  const catalog = useTraining((s) => s.baseModels);
  const catalogLoading = useTraining((s) => s.baseModelsLoading);
  const catalogError = useTraining((s) => s.baseModelsError);
  const models = useApp((s) => s.models);
  const initialized = useApp((s) => s.initialized);
  const trainingDevice = useApp((s) => s.settings?.trainingDevice ?? 'auto');
  const tokenSet = useApp((s) => !!s.settings?.huggingfaceTokenSet);
  const defaultChatModel = useApp((s) => s.settings?.defaultChatModel ?? null);
  const [showErrors, setShowErrors] = useState(false);
  const [startErrors, setStartErrors] = useState<string[] | null>(null);
  const [submitting, setSubmitting] = useState(false);

  const ctx = useMemo<WizardContext>(
    () => ({ models, datasets, env, trainingDevice, huggingfaceTokenSet: tokenSet, defaultChatModel, catalog }),
    [models, datasets, env, trainingDevice, tokenSet, defaultChatModel, catalog],
  );

  useEffect(() => {
    void useTraining.getState().loadBaseModels();
  }, []);

  const draft = wizard?.draft ?? null;
  const prefill = wizard?.prefill ?? null;
  const hasWizard = wizard !== null;

  useEffect(() => {
    if (!hasWizard || draft || !initialized) return;
    useTraining.getState().setWizardDraft(createWizardDraft(prefill, ctx));
  }, [hasWizard, draft, initialized, prefill, ctx]);

  useEffect(() => {
    if (!draft) return;
    const next = applyAutoDefaults(draft, ctx);
    if (next !== draft) useTraining.getState().setWizardDraft(next);
  }, [draft, ctx]);

  const step = wizard?.step ?? 'method';
  const steps = draft ? wizardSteps(draft.method) : [];
  const stepIndex = steps.findIndex((s) => s.id === step);

  useEffect(() => {
    if (draft && stepIndex < 0) useTraining.getState().setWizardStep('method');
  }, [draft, stepIndex]);

  if (!wizard) return null;
  if (!draft) {
    return (
      <div className="lc-tr-page">
        <EmptyNote>Preparing the wizard…</EmptyNote>
      </div>
    );
  }

  const update = (next: WizardDraft) => useTraining.getState().setWizardDraft(next);
  const errors = validateWizardStep(step, draft, ctx);
  const isRl = draft.method === 'rl';
  const info = methodInfo(draft.method);

  const go = (id: typeof step) => {
    setShowErrors(false);
    setStartErrors(null);
    useTraining.getState().setWizardStep(id);
  };
  const next = () => {
    if (errors.length > 0) {
      setShowErrors(true);
      return;
    }
    const n = adjacentStep(draft.method, step, 1);
    if (n) go(n);
  };
  const back = () => {
    const p = adjacentStep(draft.method, step, -1);
    if (p) go(p);
  };
  const start = async () => {
    const all = validateWizardStep('review', draft, ctx);
    if (all.length > 0) {
      setStartErrors(all);
      return;
    }
    setStartErrors(null);
    setSubmitting(true);
    try {
      await useTraining.getState().createJob(draftToConfig(draft));
    } finally {
      setSubmitting(false);
    }
  };

  const title = draft.method === 'rl' ? 'Become the best.' : draft.method === 'lora' ? 'Fine-tune a model.' : 'Specialize a model.';
  const visibleErrors = startErrors ?? (showErrors || step === 'review' ? errors : []);
  const quickStart = isRl && step === 'data';

  return (
    <div className="lc-tr-page lc-tr-wizard">
      <header className="lc-tr-page-head">
        <div>
          <div className="lc-eyebrow">New training job · {info.title}</div>
          <h2 className="lc-display lc-tr-page-title">{title}</h2>
        </div>
        <button type="button" className="lc-btn lc-btn-ghost" onClick={() => useTraining.getState().closeWizard()}>
          Cancel
        </button>
      </header>

      <ol className="lc-tr-steps" aria-label="Wizard steps">
        {steps.map((s, i) => (
          <li key={s.id}>
            <button
              type="button"
              className={clsx('lc-tr-step', s.id === step && 'is-active', i < stepIndex && 'is-done')}
              aria-current={s.id === step ? 'step' : undefined}
              onClick={() => go(s.id)}
            >
              <span className="lc-tr-step-index">{String(i + 1).padStart(2, '0')}</span>
              <span className="lc-tr-step-label">{s.label}</span>
            </button>
          </li>
        ))}
      </ol>

      <div className="lc-tr-wizard-body">
        {step === 'method' && <MethodStep draft={draft} ctx={ctx} update={update} />}
        {step === 'base' && <BaseStep draft={draft} ctx={ctx} update={update} loading={catalogLoading} error={catalogError} />}
        {step === 'data' && (isRl ? <ObjectiveStep draft={draft} ctx={ctx} update={update} go={go} /> : <DataStep draft={draft} ctx={ctx} update={update} />)}
        {step === 'settings' && <SettingsStep draft={draft} update={update} />}
        {step === 'output' && <OutputStep draft={draft} ctx={ctx} update={update} />}
        {step === 'review' && <ReviewStep draft={draft} ctx={ctx} go={go} />}
      </div>

      {visibleErrors.length > 0 && (
        <ul className="lc-tr-errors" role="alert">
          {visibleErrors.map((e) => (
            <li key={e}>{e}</li>
          ))}
        </ul>
      )}
      {startErrors && startErrors.some((e) => /training environment/i.test(e)) && (
        <div className="lc-tr-banner is-warn">
          LoRA and RL jobs need the training environment.{' '}
          <button type="button" className="lc-tr-textbtn" onClick={() => useTraining.getState().setTab('overview')}>
            Set it up on the Overview →
          </button>
        </div>
      )}

      <footer className="lc-tr-wizard-foot">
        <span className="lc-tr-muted lc-mono">
          Step {Math.max(1, stepIndex + 1)} / {steps.length}
        </span>
        <span className="lc-tr-spacer" />
        {stepIndex > 0 && (
          <button type="button" className="lc-btn" onClick={back}>
            ← Back
          </button>
        )}
        {quickStart && (
          <button type="button" className="lc-btn" onClick={next}>
            Customize →
          </button>
        )}
        {step !== 'review' && !quickStart && (
          <button type="button" className="lc-btn lc-btn-primary lc-tr-arrowbtn" onClick={next}>
            Next →
          </button>
        )}
        {(step === 'review' || quickStart) && (
          <button
            type="button"
            className="lc-btn lc-btn-primary lc-btn-lg lc-tr-arrowbtn"
            onClick={() => void start()}
            disabled={submitting || (step === 'review' && errors.length > 0)}
          >
            {submitting ? 'Starting…' : 'Start training →'}
          </button>
        )}
      </footer>
    </div>
  );
}

interface StepProps {
  draft: WizardDraft;
  ctx: WizardContext;
  update: (draft: WizardDraft) => void;
}

// ───────────────────────────── method ─────────────────────────────

function MethodStep({ draft, ctx, update }: StepProps) {
  const env = ctx.env;
  return (
    <>
      <div className="lc-tr-methods-grid" role="radiogroup" aria-label="Training method">
        {METHODS.map((m) => {
          const selected = draft.method === m.method;
          return (
            <button
              key={m.method}
              type="button"
              role="radio"
              aria-checked={selected}
              className={clsx('lc-tr-method is-selectable', selected && 'is-selected')}
              onClick={() => update(changeWizardMethod(draft, m.method, ctx))}
            >
              <span className="lc-tr-method-top">
                <span className="lc-hud-label" data-active={selected ? '' : undefined}>
                  {m.index}
                </span>
                <span className="lc-tr-method-tag">{m.tagline}</span>
              </span>
              <span className="lc-tr-method-title">{m.title}</span>
              <span className="lc-tr-method-desc">{m.description}</span>
              <span className="lc-tr-method-notes">
                <span className="lc-eyebrow">Time</span>
                <span>{m.time}</span>
                <span className="lc-eyebrow">Hardware</span>
                <span>{m.hardware}</span>
              </span>
              {m.needsEnv && env && !env.ready && (
                <span className="lc-tr-method-warn">{env.setupRunning ? 'The training environment is being set up.' : 'Needs the training environment (Overview → Set up).'}</span>
              )}
            </button>
          );
        })}
      </div>
    </>
  );
}

// ───────────────────────────── base model ─────────────────────────────

function BaseStep({ draft, ctx, update, loading, error }: StepProps & { loading: boolean; error: string | null }) {
  const id = useId();
  if (draft.method === 'modelfile') {
    const installed = ctx.models.find((m) => m.name === draft.baseModel);
    return (
      <div className="lc-tr-card">
        <Field
          label="Ollama model to specialize"
          htmlFor={id}
          help="Specialize builds a Modelfile on top of a model you already have. The weights don't change — it adapts tone, format and focus."
          hint={installed ? `${installed.parameterSize || '—'} · ${installed.quantization || '—'} · ${installed.family || ''}` : undefined}
        >
          <OllamaModelSelect id={id} value={draft.baseModel} onChange={(name) => update(setDraftBase(draft, name, ctx))} models={ctx.models} />
        </Field>
        {ctx.models.length === 0 && <p className="lc-tr-note">No Ollama models found — is Ollama running? Pull a model first (e.g. ollama pull qwen3:4b).</p>}
      </div>
    );
  }
  return (
    <BaseModelPicker
      value={draft.baseModel}
      onSelect={(baseId, facts) => update(setDraftBase(draft, baseId, ctx, facts))}
      catalog={ctx.catalog}
      loading={loading}
      error={error}
      onReload={() => void useTraining.getState().loadBaseModels(true)}
      vramGb={ctx.env?.gpuMemoryGb ?? null}
      tokenSet={ctx.huggingfaceTokenSet}
    />
  );
}

// ───────────────────────────── data (lora / modelfile) ─────────────────────────────

function DataStep({ draft, ctx, update }: StepProps) {
  const systemId = useId();
  const evalId = useId();
  const lora = draft.method === 'lora';
  const toggle = (datasetId: string) => {
    const has = draft.datasetIds.includes(datasetId);
    const datasetIds = has ? draft.datasetIds.filter((x) => x !== datasetId) : [...draft.datasetIds, datasetId];
    let name = draft.name;
    if (!draft.nameTouched && datasetIds.length > 0) {
      const first = ctx.datasets.find((d) => d.id === datasetIds[0]);
      if (first) name = sanitizeModelName(first.name) || name;
    }
    update({ ...draft, datasetIds, name, evalDatasetId: draft.evalDatasetId === datasetId && !has ? null : draft.evalDatasetId });
  };

  return (
    <div className="lc-tr-stack">
      {!lora && (
        <div className="lc-tr-card">
          <Field
            label="What should the model do?"
            htmlFor={systemId}
            hint="A teacher model refines this into the final SYSTEM prompt. Datasets below add up to 12 diverse few-shot examples."
          >
            <textarea
              id={systemId}
              className="lc-input"
              rows={5}
              value={draft.systemPrompt}
              onChange={(e) => update({ ...draft, systemPrompt: e.target.value })}
              placeholder="You write PostgreSQL queries for analysts. Answer with one query in a sql code block, then one sentence explaining it."
            />
          </Field>
        </div>
      )}
      <section className="lc-tr-section">
        <div className="lc-tr-section-head">
          <span className="lc-eyebrow">{lora ? 'Training data' : 'Examples (optional)'}</span>
          <span className="lc-tr-muted">{draft.datasetIds.length} selected</span>
          <span className="lc-tr-spacer" />
          <button type="button" className="lc-tr-textbtn" onClick={() => useTraining.getState().openDataset(null)}>
            Manage datasets →
          </button>
        </div>
        <DatasetChecklist
          datasets={ctx.datasets}
          selected={draft.datasetIds}
          onToggle={toggle}
          requireChat={lora}
        />
      </section>
      {lora && (
        <div className="lc-tr-card">
          <Field
            label="Eval dataset (optional)"
            htmlFor={evalId}
            help="Scores the imported model on prompts it never trained on. Without one, 5 % of the training data is held out for the eval loss."
          >
            <select
              id={evalId}
              className="lc-input lc-select lc-tr-select"
              value={draft.evalDatasetId ?? ''}
              onChange={(e) => update({ ...draft, evalDatasetId: e.target.value || null })}
            >
              <option value="">None — hold out 5 % automatically</option>
              {ctx.datasets
                .filter((d) => !draft.datasetIds.includes(d.id) && d.examples > 0)
                .map((d) => (
                  <option key={d.id} value={d.id}>
                    {d.name} · {d.examples.toLocaleString()} examples
                  </option>
                ))}
            </select>
          </Field>
        </div>
      )}
    </div>
  );
}

function DatasetChecklist({
  datasets,
  selected,
  onToggle,
  requireChat,
}: {
  datasets: DatasetInfo[];
  selected: string[];
  onToggle: (id: string) => void;
  requireChat: boolean;
}) {
  if (datasets.length === 0) {
    return (
      <EmptyNote
        action={
          <button type="button" className="lc-btn lc-tr-arrowbtn" onClick={() => useTraining.getState().openDataset(null)}>
            Create a dataset →
          </button>
        }
      >
        No datasets yet. Create one from a folder, your chats, Hugging Face or synthetic data — the wizard keeps your draft.
      </EmptyNote>
    );
  }
  return (
    <ul className="lc-tr-checklist">
      {datasets.map((d) => {
        const checked = selected.includes(d.id);
        const wrongKind = requireChat && d.kind !== 'chat';
        const disabled = !checked && (wrongKind || d.examples === 0);
        return (
          <li key={d.id}>
            <label
              className={clsx('lc-tr-checkrow', checked && 'is-checked', disabled && 'is-disabled')}
              title={wrongKind ? 'LoRA fine-tuning uses chat datasets' : d.examples === 0 ? 'This dataset has no examples yet' : d.description || undefined}
            >
              <input type="checkbox" checked={checked} disabled={disabled} onChange={() => onToggle(d.id)} />
              <span className="lc-tr-checkrow-main">{d.name}</span>
              <span className="lc-hud-label">{d.kind}</span>
              {d.building && <StatusChip tone="running">Building</StatusChip>}
              <span className="lc-tr-muted lc-mono">
                {d.examples.toLocaleString()} ex · {formatTokens(d.tokensEstimate)} tok
              </span>
            </label>
          </li>
        );
      })}
    </ul>
  );
}

// ───────────────────────────── objective (rl) ─────────────────────────────

function ObjectiveStep({ draft, ctx, update, go }: StepProps & { go: (id: 'base' | 'settings' | 'output') => void }) {
  const objectiveId = useId();
  const teacherId = useId();
  const judgeId = useId();
  const urlsId = useId();
  const folderId = useId();
  const [showSources, setShowSources] = useState(false);
  const plan = useMemo(() => rlPlan(draft, ctx), [draft, ctx]);
  const rl = draft.rl;
  const vram = ctx.catalog?.gpuMemoryGb ?? ctx.env?.gpuMemoryGb ?? null;
  const auto = isAutoBase(draft.baseModel);
  const option = findBaseOption(ctx.catalog, auto ? resolveAutoBase(ctx.catalog, vram).id : draft.baseModel);
  const fit = option ? optionFit(option, vram) : vramFit(plan.base.paramsB, vram);
  const setRl = (patch: Partial<typeof rl>) => update({ ...draft, rl: { ...rl, ...patch } });
  const urlsText = rl.sources.urls.join('\n');
  const urlCount = rl.sources.urls.filter((u) => u.trim()).length;

  return (
    <div className="lc-tr-objective">
      <div className="lc-tr-objective-main">
        <label htmlFor={objectiveId} className="lc-tr-best is-large">
          <span className="lc-tr-best-prefix">Become the best at</span>
          <textarea
            id={objectiveId}
            className="lc-tr-best-input"
            rows={2}
            value={objectiveTopic(rl.objective)}
            onChange={(e) => update(setDraftObjective(draft, objectiveFromInput(e.target.value)))}
            placeholder="writing PostgreSQL queries for analytics questions"
            autoFocus={!rl.objective}
            spellCheck
            maxLength={600}
          />
        </label>
        <p className="lc-tr-note">
          That's the only thing you have to fill in. Be specific about the task and what a great answer looks like — the judge
          rewards exactly that.
        </p>

        <section className="lc-tr-section">
          <div className="lc-tr-section-head">
            <span className="lc-eyebrow">Chosen automatically</span>
          </div>
          <dl className="lc-tr-autolist">
            <dt>Base model</dt>
            <dd>
              <span>
                {auto ? 'Auto → ' : ''}
                <strong>{plan.base.label}</strong>
                {!plan.base.label.toUpperCase().includes(formatParamsB(plan.base.paramsB)) && (
                  <span className="lc-tr-muted"> {formatParamsB(plan.base.paramsB)}</span>
                )}
              </span>
              <FitBadge {...fit} />
              <button type="button" className="lc-tr-textbtn" onClick={() => go('base')}>
                Change
              </button>
            </dd>
            <dt>
              <label htmlFor={teacherId}>Teacher</label>
            </dt>
            <dd>
              <OllamaModelSelect
                id={teacherId}
                value={rl.teacherModel}
                onChange={(name) =>
                  update({
                    ...draft,
                    teacherTouched: true,
                    rl: { ...rl, teacherModel: name, judgeModel: !draft.teacherTouched || rl.judgeModel === rl.teacherModel ? name : rl.judgeModel },
                  })
                }
                models={ctx.models}
              />
            </dd>
            <dt>
              <label htmlFor={judgeId}>Judge</label>
            </dt>
            <dd>
              <OllamaModelSelect
                id={judgeId}
                value={rl.judgeModel}
                onChange={(name) => update({ ...draft, teacherTouched: true, rl: { ...rl, judgeModel: name } })}
                models={ctx.models}
              />
            </dd>
            <dt>Data</dt>
            <dd>
              <span>
                {[
                  rl.sources.huggingface && 'Hugging Face datasets',
                  rl.sources.synthetic && 'synthetic prompts',
                  urlCount > 0 && `${urlCount} web page${urlCount === 1 ? '' : 's'}`,
                  rl.sources.folder && 'a folder',
                  draft.datasetIds.length > 0 && `${draft.datasetIds.length} dataset${draft.datasetIds.length === 1 ? '' : 's'}`,
                ]
                  .filter(Boolean)
                  .join(' + ') || 'no sources'}
              </span>
              <button type="button" className="lc-tr-textbtn" onClick={() => setShowSources((v) => !v)} aria-expanded={showSources}>
                {showSources ? 'Done' : 'Change'}
              </button>
            </dd>
            <dt>Rounds</dt>
            <dd>
              <span className="lc-mono">
                {rl.rounds} × {rl.promptsPerRound} prompts × {rl.samplesPerPrompt} samples · target {rl.targetScore}
              </span>
              <button type="button" className="lc-tr-textbtn" onClick={() => go('settings')}>
                Change
              </button>
            </dd>
            <dt>Output</dt>
            <dd>
              <span className="lc-mono">{draft.name || '—'}</span>
              <button type="button" className="lc-tr-textbtn" onClick={() => go('output')}>
                Change
              </button>
            </dd>
          </dl>
          {ctx.catalog && ctx.catalog.suggestedTeachers.length > 0 && !draft.teacherTouched && (
            <p className="lc-tr-note">
              Teacher and judge default to the strongest installed model. A strong judge matters most: the student gets better at
              what the judge rewards.
            </p>
          )}
        </section>

        {showSources && (
          <div className="lc-tr-card lc-tr-stack">
            <Toggle
              checked={rl.sources.huggingface}
              onChange={(v) => setRl({ sources: { ...rl.sources, huggingface: v } })}
              label="Hugging Face datasets"
              description="The teacher searches the Hub per sub-skill and imports prompts from relevant datasets."
            />
            <Toggle
              checked={rl.sources.synthetic}
              onChange={(v) => setRl({ sources: { ...rl.sources, synthetic: v } })}
              label="Synthetic prompts"
              description="The teacher writes prompts across sub-skills and difficulty levels."
            />
            <Field label="Web pages (one per line)" htmlFor={urlsId}>
              <textarea
                id={urlsId}
                className="lc-input lc-mono"
                rows={3}
                value={urlsText}
                onChange={(e) =>
                  setRl({
                    sources: {
                      ...rl.sources,
                      urls: e.target.value ? e.target.value.split(/\r?\n/).map((u) => u.trimEnd()) : [],
                    },
                  })
                }
                placeholder="https://www.postgresql.org/docs/current/queries.html"
                spellCheck={false}
              />
            </Field>
            <Field label="Folder (optional)" htmlFor={folderId}>
              <FolderInput id={folderId} value={rl.sources.folder ?? ''} onChange={(path) => setRl({ sources: { ...rl.sources, folder: path || null } })} />
            </Field>
            {ctx.datasets.some((d) => d.kind === 'chat' && d.examples > 0) && (
              <div>
                <div className="lc-eyebrow lc-tr-stack-label">Also use my datasets</div>
                <DatasetChecklist
                  datasets={ctx.datasets.filter((d) => d.kind === 'chat')}
                  selected={draft.datasetIds}
                  onToggle={(id) =>
                    update({
                      ...draft,
                      datasetIds: draft.datasetIds.includes(id) ? draft.datasetIds.filter((x) => x !== id) : [...draft.datasetIds, id],
                    })
                  }
                  requireChat
                />
              </div>
            )}
          </div>
        )}
      </div>

      <aside className="lc-tr-objective-side">
        <RlTimeline plan={plan} />
        {ctx.env && !ctx.env.ready && (
          <div className="lc-tr-banner is-warn">
            {ctx.env.setupRunning ? 'The training environment is being set up — you can start once it is ready.' : 'Set up the training environment before starting.'}{' '}
            {!ctx.env.setupRunning && (
              <button type="button" className="lc-tr-textbtn" onClick={() => useTraining.getState().setTab('overview')}>
                Set up →
              </button>
            )}
          </div>
        )}
      </aside>
    </div>
  );
}

/** "What will happen" — the steps of a Become-the-best job with honest time ranges. */
export function RlTimeline({ plan, compact = false }: { plan: RlPlan; compact?: boolean }) {
  return (
    <section className={clsx('lc-tr-timeline', compact && 'is-compact')} aria-label="What will happen">
      <div className="lc-tr-timeline-head">
        <span className="lc-eyebrow">What will happen</span>
        <span className="lc-tr-timeline-total lc-mono">{formatMinutesRange(plan.lowMin, plan.highMin)}</span>
      </div>
      <ol className="lc-tr-timeline-list">
        {plan.steps.map((s, i) => (
          <li key={s.id} className="lc-tr-timeline-step">
            <span className="lc-tr-timeline-index lc-mono">{String(i + 1).padStart(2, '0')}</span>
            <div className="lc-tr-timeline-body">
              <div className="lc-tr-timeline-row">
                <span className="lc-tr-timeline-label">{s.label}</span>
                <span className="lc-tr-spacer" />
                <span className="lc-tr-timeline-time lc-mono">{s.highMin < 1 ? '< 1 min' : formatMinutesRange(s.lowMin, s.highMin)}</span>
              </div>
              {!compact && <p className="lc-tr-timeline-detail">{s.detail}</p>}
            </div>
          </li>
        ))}
      </ol>
      <p className="lc-tr-note">
        Estimates assume a local teacher/judge in Ollama; cloud or faster models finish sooner. Nothing is uploaded — data
        stays on this machine.
      </p>
    </section>
  );
}

// ───────────────────────────── settings ─────────────────────────────

function SettingsStep({ draft, update }: Omit<StepProps, 'ctx'>) {
  const deviceId = useId();
  const rl = draft.method === 'rl';
  return (
    <div className="lc-tr-stack">
      <div className="lc-tr-card">
        <div className="lc-tr-section-head">
          <span className="lc-eyebrow">Hardware</span>
        </div>
        <Field
          label="Device"
          htmlFor={deviceId}
          help="Auto uses the GPU when PyTorch sees one (ROCm on AMD, CUDA on NVIDIA) and falls back to the CPU."
        >
          <select
            id={deviceId}
            className="lc-input lc-select lc-tr-select"
            value={draft.device}
            onChange={(e) => update({ ...draft, device: e.target.value as WizardDraft['device'] })}
          >
            <option value="auto">Auto — GPU when available</option>
            <option value="gpu">GPU</option>
            <option value="cpu">CPU only (very slow)</option>
          </select>
        </Field>
      </div>

      <div className="lc-tr-card">
        <div className="lc-tr-section-head">
          <span className="lc-eyebrow">LoRA training</span>
          <span className="lc-tr-muted">
            Effective batch {draft.hyper.batchSize * draft.hyper.gradAccum} · adapter scale {Math.round((draft.hyper.loraAlpha / draft.hyper.loraRank) * 100) / 100}
          </span>
          <span className="lc-tr-spacer" />
          <button type="button" className="lc-tr-textbtn" onClick={() => update({ ...draft, hyper: defaultHyper(draft.method) })}>
            Reset defaults
          </button>
        </div>
        <div className="lc-tr-formgrid">
          {HYPER_FIELDS.map((f) => (
            <NumberField
              key={f.key}
              label={f.label}
              value={draft.hyper[f.key]}
              onChange={(v) => update({ ...draft, hyper: { ...draft.hyper, [f.key]: v } })}
              min={f.min}
              max={f.max}
              integer={f.integer}
              help={f.why}
              format={f.key === 'learningRate' ? formatLearningRate : undefined}
            />
          ))}
        </div>
      </div>

      {rl && (
        <div className="lc-tr-card">
          <div className="lc-tr-section-head">
            <span className="lc-eyebrow">Reinforcement rounds</span>
            <span className="lc-tr-spacer" />
            <button
              type="button"
              className="lc-tr-textbtn"
              onClick={() => {
                const d = defaultRlConfig(draft.rl.objective, draft.rl.teacherModel, draft.rl.judgeModel);
                update({ ...draft, rl: { ...d, sources: draft.rl.sources } });
              }}
            >
              Reset defaults
            </button>
          </div>
          <div className="lc-tr-formgrid">
            {RL_FIELDS.map((f) => (
              <NumberField
                key={f.key}
                label={f.label}
                value={draft.rl[f.key]}
                onChange={(v) => update({ ...draft, rl: { ...draft.rl, [f.key]: v } })}
                min={f.min}
                max={f.max}
                integer={f.integer}
                help={f.why}
              />
            ))}
          </div>
          <div className="lc-tr-field">
            <div className="lc-tr-field-label">
              <span className="lc-eyebrow">Algorithm</span>
            </div>
            <div className="lc-tr-optioncards" role="radiogroup" aria-label="Algorithm">
              {ALGORITHMS.map((a) => (
                <button
                  key={a.value}
                  type="button"
                  role="radio"
                  aria-checked={draft.rl.algorithm === a.value}
                  className={clsx('lc-tr-optioncard', draft.rl.algorithm === a.value && 'is-selected')}
                  onClick={() => update({ ...draft, rl: { ...draft.rl, algorithm: a.value } })}
                >
                  <span className="lc-tr-optioncard-label">{a.label}</span>
                  <span className="lc-tr-optioncard-why">{a.why}</span>
                </button>
              ))}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

// ───────────────────────────── output ─────────────────────────────

function OutputStep({ draft, ctx, update }: StepProps) {
  const nameId = useId();
  const systemId = useId();
  const nameError = validateModelName(draft.name);
  const suggestion =
    draft.method === 'rl' && draft.rl.objective.trim()
      ? suggestModelName(draft.rl.objective)
      : sanitizeModelName(ctx.datasets.find((d) => d.id === draft.datasetIds[0])?.name ?? '') || null;

  return (
    <div className="lc-tr-stack">
      <div className="lc-tr-card">
        <Field
          label="Model name in Ollama"
          htmlFor={nameId}
          error={draft.name ? nameError : null}
          hint={
            <>
              Chat with it as <span className="lc-mono">{draft.name || 'name'}:latest</span>.
              {suggestion && suggestion !== draft.name && (
                <>
                  {' '}
                  <button type="button" className="lc-tr-textbtn" onClick={() => update({ ...draft, name: suggestion, nameTouched: false })}>
                    Use “{suggestion}”
                  </button>
                </>
              )}
            </>
          }
        >
          <input
            id={nameId}
            className={clsx('lc-input lc-mono', draft.name && nameError && 'is-invalid')}
            value={draft.name}
            onChange={(e) => update({ ...draft, name: e.target.value.toLowerCase(), nameTouched: true })}
            onBlur={() => {
              const clean = sanitizeModelName(draft.name);
              if (clean && clean !== draft.name) update({ ...draft, name: clean });
            }}
            spellCheck={false}
            autoComplete="off"
            maxLength={80}
          />
        </Field>
      </div>

      {draft.method !== 'modelfile' && (
        <div className="lc-tr-card">
          <div className="lc-tr-field-label">
            <span className="lc-eyebrow">Quantization</span>
          </div>
          <div className="lc-tr-optioncards" role="radiogroup" aria-label="Quantization">
            {QUANTIZATIONS.map((q) => (
              <button
                key={q.value}
                type="button"
                role="radio"
                aria-checked={draft.quantize === q.value}
                className={clsx('lc-tr-optioncard', draft.quantize === q.value && 'is-selected')}
                onClick={() => update({ ...draft, quantize: q.value })}
              >
                <span className="lc-tr-optioncard-label lc-mono">{q.label}</span>
                <span className="lc-tr-optioncard-why">{q.why}</span>
              </button>
            ))}
          </div>
        </div>
      )}

      {draft.method !== 'modelfile' && (
        <div className="lc-tr-card">
          <Field
            label="System prompt (optional)"
            htmlFor={systemId}
            hint="Baked into the imported Ollama model as its SYSTEM prompt."
          >
            <textarea
              id={systemId}
              className="lc-input"
              rows={3}
              value={draft.systemPrompt}
              onChange={(e) => update({ ...draft, systemPrompt: e.target.value })}
            />
          </Field>
        </div>
      )}
    </div>
  );
}

// ───────────────────────────── review ─────────────────────────────

function ReviewStep({ draft, ctx, go }: { draft: WizardDraft; ctx: WizardContext; go: (id: 'method' | 'base' | 'data' | 'settings' | 'output') => void }) {
  const warnings = wizardWarnings(draft, ctx);
  const estimate = estimateDuration(draft, ctx);
  const config = draftToConfig(draft);
  const plan = draft.method === 'rl' ? rlPlan(draft, ctx) : null;
  const vram = ctx.catalog?.gpuMemoryGb ?? ctx.env?.gpuMemoryGb ?? null;
  const datasetNames = config.datasetIds.map((id) => ctx.datasets.find((d) => d.id === id)?.name ?? 'deleted dataset');
  const baseText =
    draft.method === 'modelfile'
      ? config.baseModel
      : isAutoBase(config.baseModel)
        ? `Auto → ${resolveAutoBase(ctx.catalog, vram).label}`
        : baseModelLabel(config.baseModel);

  const row = (label: string, value: ReactNode, edit?: 'method' | 'base' | 'data' | 'settings' | 'output') => (
    <>
      <dt>{label}</dt>
      <dd>
        <span>{value}</span>
        {edit && (
          <button type="button" className="lc-tr-textbtn" onClick={() => go(edit)}>
            Edit
          </button>
        )}
      </dd>
    </>
  );

  return (
    <div className="lc-tr-review-grid">
      <div className="lc-tr-card">
        <dl className="lc-tr-review">
          {row('Method', methodInfo(config.method).title, 'method')}
          {row('Base model', <span className="lc-mono">{baseText}</span>, 'base')}
          {config.rl && row('Objective', config.rl.objective, 'data')}
          {config.rl &&
            row(
              'Teacher / judge',
              <span className="lc-mono">
                {config.rl.teacherModel || '—'} / {config.rl.judgeModel || '—'}
              </span>,
              'data',
            )}
          {config.rl &&
            row(
              'Sources',
              [
                config.rl.sources.huggingface && 'Hugging Face',
                config.rl.sources.synthetic && 'Synthetic',
                config.rl.sources.urls.length > 0 && `${config.rl.sources.urls.length} URLs`,
                config.rl.sources.folder,
              ]
                .filter(Boolean)
                .join(' · ') || '—',
              'data',
            )}
          {(config.method !== 'rl' || datasetNames.length > 0) && row('Datasets', datasetNames.length > 0 ? datasetNames.join(', ') : '—', 'data')}
          {config.method === 'modelfile' && row('Instructions', config.systemPrompt || '—', 'data')}
          {config.evalDatasetId && row('Eval dataset', ctx.datasets.find((d) => d.id === config.evalDatasetId)?.name ?? '—', 'data')}
          {config.method !== 'modelfile' &&
            row(
              'Training',
              <span className="lc-mono">
                {config.hyper.epochs} ep · lr {formatLearningRate(config.hyper.learningRate)} · r{config.hyper.loraRank} · batch{' '}
                {config.hyper.batchSize}×{config.hyper.gradAccum} · seq {config.hyper.maxSeqLen} · {config.device}
              </span>,
              'settings',
            )}
          {config.rl &&
            row(
              'Rounds',
              <span className="lc-mono">
                {config.rl.rounds} × {config.rl.promptsPerRound} × {config.rl.samplesPerPrompt} · eval {config.rl.evalSize} · target{' '}
                {config.rl.targetScore} · {ALGORITHMS.find((a) => a.value === config.rl?.algorithm)?.label}
              </span>,
              'settings',
            )}
          {row(
            'Output',
            <span className="lc-mono">
              {config.name || '—'}:latest{config.method !== 'modelfile' ? ` · ${config.quantize}` : ''}
            </span>,
            'output',
          )}
        </dl>
      </div>
      <div className="lc-tr-stack">
        <div className="lc-tr-estimate">
          <span className="lc-eyebrow">Estimated time</span>
          <strong className="lc-tr-estimate-value">{formatMinutesRange(estimate.lowMin, estimate.highMin)}</strong>
          <p className="lc-tr-note">{estimate.note}</p>
        </div>
        {plan && <RlTimeline plan={plan} compact />}
        {warnings.length > 0 && (
          <ul className="lc-tr-warnings">
            {warnings.map((w) => (
              <li key={w}>{w}</li>
            ))}
          </ul>
        )}
      </div>
    </div>
  );
}
