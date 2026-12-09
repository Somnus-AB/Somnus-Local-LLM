import { useEffect, useMemo, useState } from 'react';
import { clsx } from 'clsx';
import { LoaderCircle, ShieldAlert, ShieldCheck, TriangleAlert, WandSparkles, Zap } from 'lucide-react';
import type { ReinforceConfig, ReinforceRun } from '../../../shared/protocol';
import { api } from '../../api/rest';
import { errorMessage, samePath } from '../../lib/format';
import { useApp } from '../../state/store';
import { useReinforce, type NewRunDraft } from '../../state/reinforceStore';
import { contextWindowChoices, effortLabel } from '../conversation/composerLogic';
import { AUTOPILOT_EXPLANATION, autopilotOn, autopilotPatch, yoloPatch } from './chat/autopilotLogic';
import { ChecksEditor, checkInputId } from './ChecksEditor';
import { FolderField } from './FolderField';
import { LibraryPicker } from '../conversation/LibraryPicker';
import { Field, FormSection, ModelFitNote, ModelSelect, NumberInput, Toggle } from './formParts';
import {
  defaultBuilder,
  REINFORCE_LIMITS,
  defaultReinforceConfig,
  deriveTitle,
  effortChoices,
  formatScore,
  mergeSuggestion,
  normalizeConfig,
  patchConfig,
  validateConfig,
  type ConfigIssue,
} from './reinforceLogic';

const MAX_RECENT_WORKSPACES = 10;

function fieldDomId(field: string): string {
  if (field.startsWith('check:')) return checkInputId(field.slice('check:'.length));
  if (field === 'checks') return 'lc-rf-checks-add';
  return `lc-rf-f-${field}`;
}

function focusField(field: string): void {
  const el = document.getElementById(fieldDomId(field));
  if (!el) return;
  el.scrollIntoView({ block: 'center', behavior: 'smooth' });
  el.focus({ preventScroll: true });
}

function rememberWorkspace(path: string): void {
  const app = useApp.getState();
  const settings = app.settings;
  if (!settings) return;
  const current = settings.recentWorkspaces ?? [];
  const next = [path, ...current.filter((p) => !samePath(p, path))].slice(0, MAX_RECENT_WORKSPACES);
  if (next.length === current.length && next.every((p, i) => p === current[i])) return;
  void app.updateSettings({ recentWorkspaces: next });
}

/** The new-run form (also edits draft runs). Its state lives in the Reinforce store so it survives navigation. */
export function NewRunForm() {
  const draft = useReinforce((s) => s.draft);
  const settings = useApp((s) => s.settings);
  const models = useApp((s) => s.models);

  useEffect(() => {
    if (!useReinforce.getState().draft) {
      useReinforce.getState().setDraft({ title: '', config: defaultReinforceConfig(settings, models, useApp.getState().gpuMemoryGb), editingRunId: null });
    }
  }, [draft, settings, models]);

  if (!draft) return null;
  return <NewRunFormBody draft={draft} />;
}

function NewRunFormBody({ draft }: { draft: NewRunDraft }) {
  const settings = useApp((s) => s.settings);
  const models = useApp((s) => s.models);
  const config = draft.config;
  const editing = draft.editingRunId !== null;

  const [showIssues, setShowIssues] = useState(false);
  const [folderError, setFolderError] = useState<string | null>(null);
  const [submitting, setSubmitting] = useState<'start' | 'save' | null>(null);
  const [suggesting, setSuggesting] = useState(false);
  const [suggestion, setSuggestion] = useState<{ level: 'info' | 'error'; text: string } | null>(null);

  const setDraft = (next: NewRunDraft) => useReinforce.getState().setDraft(next);
  const update = (patch: Partial<ReinforceConfig>) => {
    const d = useReinforce.getState().draft;
    if (!d) return;
    setDraft({ ...d, config: patchConfig(d.config, patch, useApp.getState().models) });
  };

  // Fill in the builder model once the model list arrives (with its context window when chosen automatically).
  useEffect(() => {
    if (config.builderModel || models.length === 0) return;
    const d = useReinforce.getState().draft;
    if (!d || d.config.builderModel) return;
    const { builderModel, contextWindow } = defaultBuilder(settings, models, useApp.getState().gpuMemoryGb);
    setDraft({ ...d, config: patchConfig(d.config, { builderModel, contextWindow }, models) });
  }, [config.builderModel, models, settings]);

  const issues = useMemo<ConfigIssue[]>(
    () => (showIssues ? validateConfig(normalizeConfig(config), models) : []),
    [showIssues, config, models],
  );
  const issueFor = (field: string) => issues.find((i) => i.field === field)?.message ?? null;

  const builderInfo = models.find((m) => m.name === config.builderModel) ?? null;
  const efforts = effortChoices(builderInfo);
  const contextChoices = contextWindowChoices(builderInfo?.contextLength ?? null, config.contextWindow);
  const canSuggest = config.goal.trim() !== '' && config.workspace.trim() !== '';
  const autopilot = autopilotOn(config);

  const suggest = async () => {
    if (!canSuggest || suggesting) return;
    setSuggesting(true);
    setSuggestion(null);
    try {
      const result = await useReinforce.getState().suggest({ workspace: config.workspace.trim(), goal: config.goal.trim() });
      const d = useReinforce.getState().draft;
      if (!d) return;
      const merged = mergeSuggestion(d.config, result);
      setDraft({ ...d, config: merged });
      const count = Array.isArray(result.checks) ? result.checks.length : 0;
      setSuggestion(
        count > 0
          ? { level: 'info', text: `${count} ${count === 1 ? 'check' : 'checks'} suggested. Review and adjust them below.` }
          : { level: 'info', text: 'No checks could be derived from this folder. Add them manually.' },
      );
    } catch (err) {
      setSuggestion({ level: 'error', text: `Couldn't suggest checks: ${errorMessage(err)}` });
    } finally {
      setSuggesting(false);
    }
  };

  const submit = async (start: boolean) => {
    if (submitting) return;
    const normalized = normalizeConfig(config);
    const found = validateConfig(normalized, models);
    setShowIssues(true);
    if (found.length > 0) {
      focusField(found[0].field);
      return;
    }
    setSubmitting(start ? 'start' : 'save');
    try {
      let workspace = normalized.workspace;
      try {
        const listing = await api.browse(workspace);
        workspace = listing.path || workspace;
      } catch (err) {
        setFolderError(`Can't open that folder: ${errorMessage(err)}`);
        focusField('workspace');
        return;
      }
      const finalConfig: ReinforceConfig = { ...normalized, workspace };
      const title = draft.title.trim() || deriveTitle(finalConfig.goal);
      const store = useReinforce.getState();
      let run: ReinforceRun | null;
      if (draft.editingRunId) {
        run = await store.updateRun(draft.editingRunId, { title, config: finalConfig });
        if (run && start) await store.runAction(run.id, 'start');
      } else {
        run = await store.createRun({ config: finalConfig, title, start });
      }
      if (!run) return;
      rememberWorkspace(workspace);
      store.setDraft(null);
      store.onRunCreated(run);
    } finally {
      setSubmitting(null);
    }
  };

  const reset = () => {
    setShowIssues(false);
    setFolderError(null);
    setSuggestion(null);
    setDraft({ title: '', config: defaultReinforceConfig(settings, models, useApp.getState().gpuMemoryGb), editingRunId: null });
  };

  const cancelEdit = () => {
    const runId = draft.editingRunId;
    const store = useReinforce.getState();
    store.setDraft(null);
    if (runId) store.selectRun(runId);
    else store.showHome();
  };

  return (
    <form
      className="lc-rf-form"
      aria-labelledby="lc-rf-form-title"
      noValidate
      onSubmit={(e) => {
        // Enter in a field must never start an autonomous run by accident.
        e.preventDefault();
      }}
    >
      <header className="lc-rf-form-head">
        <div>
          <span className="lc-rf-eyebrow">{editing ? 'Edit draft run' : 'New run'}</span>
          <h2 id="lc-rf-form-title" className="lc-rf-form-title">
            {editing ? 'Adjust the loop.' : 'Configure the loop.'}
          </h2>
        </div>
        <div className="lc-rf-row">
          {editing && (
            <button type="button" className="lc-rf-btn lc-rf-btn-ghost" onClick={cancelEdit}>
              Cancel
            </button>
          )}
          <button type="button" className="lc-rf-btn lc-rf-btn-ghost" onClick={reset} title="Start over with defaults">
            Reset
          </button>
        </div>
      </header>

      <FormSection id="goal" n="01" title="Goal" hint="Describe the result you want. The builder works toward it every iteration.">
        <Field label="Goal" htmlFor="lc-rf-f-goal" error={issueFor('goal')}>
          <textarea
            id="lc-rf-f-goal"
            className="lc-rf-textarea lc-rf-goal"
            rows={5}
            value={config.goal}
            placeholder="Build a todo app with add, complete and delete, saved in localStorage, with a clean dark UI and keyboard shortcuts."
            onChange={(e) => update({ goal: e.target.value })}
          />
        </Field>
        <div className="lc-rf-grid lc-rf-grid-2">
          <Field label="Project folder" htmlFor="lc-rf-f-workspace" error={folderError ?? issueFor('workspace')}>
            <FolderField
              id="lc-rf-f-workspace"
              value={config.workspace}
              newFolderGoal={config.goal}
              invalid={!!(folderError ?? issueFor('workspace'))}
              onChange={(path) => {
                setFolderError(null);
                update({ workspace: path });
              }}
            />
          </Field>
          <Field label="Title" htmlFor="lc-rf-f-title" optional>
            <input
              id="lc-rf-f-title"
              className="lc-rf-input"
              value={draft.title}
              maxLength={200}
              placeholder={deriveTitle(config.goal) || 'Taken from the goal'}
              onChange={(e) => {
                const d = useReinforce.getState().draft;
                if (d) setDraft({ ...d, title: e.target.value });
              }}
            />
          </Field>
        </div>
        <Field
          label="Success criteria"
          htmlFor="lc-rf-f-successCriteria"
          hint="How the judge decides the goal is met. Concrete and testable works best."
        >
          <textarea
            id="lc-rf-f-successCriteria"
            className="lc-rf-textarea"
            rows={3}
            value={config.successCriteria}
            placeholder="All tests pass; items persist after reload; no console errors; works at 375 px width."
            onChange={(e) => update({ successCriteria: e.target.value })}
          />
        </Field>
      </FormSection>

      <FormSection
        id="checks"
        n="02"
        title="Checks"
        hint="Every iteration is scored by these checks (weighted mean, 0–100)."
        aside={
          <button
            type="button"
            className="lc-rf-btn"
            onClick={() => void suggest()}
            disabled={!canSuggest || suggesting}
            title={canSuggest ? 'Inspect the folder and suggest checks for this goal' : 'Enter a goal and a folder first'}
          >
            {suggesting ? (
              <LoaderCircle size={13} className="lc-spin" aria-hidden="true" />
            ) : (
              <WandSparkles size={13} aria-hidden="true" />
            )}
            {suggesting ? 'Suggesting…' : 'Suggest checks'}
          </button>
        }
      >
        {suggestion && (
          <div className={clsx('lc-rf-callout', suggestion.level === 'error' ? 'is-error' : 'is-info')} role="status">
            <span>{suggestion.text}</span>
          </div>
        )}
        <ChecksEditor
          checks={config.checks}
          onChange={(checks) => update({ checks })}
          issues={issues}
          appUrl={config.appUrl?.trim() ? config.appUrl.trim() : null}
          error={issueFor('checks')}
        />
      </FormSection>

      <FormSection
        id="app"
        n="03"
        title="App"
        optional
        hint="Started before HTTP and browser checks and stopped afterwards. Check URLs can use {appUrl}."
      >
        <div className="lc-rf-grid lc-rf-grid-3">
          <Field label="Start command" htmlFor="lc-rf-f-appStartCommand">
            <input
              id="lc-rf-f-appStartCommand"
              className="lc-rf-input lc-rf-mono"
              value={config.appStartCommand ?? ''}
              placeholder="npm run dev"
              spellCheck={false}
              autoComplete="off"
              onChange={(e) => update({ appStartCommand: e.target.value })}
            />
          </Field>
          <Field label="App URL" htmlFor="lc-rf-f-appUrl" error={issueFor('appUrl')}>
            <input
              id="lc-rf-f-appUrl"
              className="lc-rf-input lc-rf-mono"
              value={config.appUrl ?? ''}
              placeholder="http://localhost:5173"
              spellCheck={false}
              autoComplete="off"
              onChange={(e) => update({ appUrl: e.target.value })}
            />
          </Field>
          <Field label="Ready when output contains" htmlFor="lc-rf-f-appReadyPattern" hint="Waits up to 60 s.">
            <input
              id="lc-rf-f-appReadyPattern"
              className="lc-rf-input lc-rf-mono"
              value={config.appReadyPattern ?? ''}
              placeholder="Local:"
              spellCheck={false}
              autoComplete="off"
              onChange={(e) => update({ appReadyPattern: e.target.value })}
            />
          </Field>
        </div>
      </FormSection>

      <FormSection id="models" n="04" title="Models" hint="The builder writes the code. The judge plans, scores and reflects.">
        <div className="lc-rf-grid lc-rf-grid-4">
          <Field label="Builder model" htmlFor="lc-rf-f-builderModel" error={issueFor('builderModel')}>
            <ModelSelect
              id="lc-rf-f-builderModel"
              value={config.builderModel || null}
              models={models}
              invalid={!!issueFor('builderModel')}
              onChange={(v) => update({ builderModel: v ?? '' })}
            />
          </Field>
          <Field label="Judge model" htmlFor="lc-rf-f-judgeModel" error={issueFor('judgeModel')}>
            <ModelSelect
              id="lc-rf-f-judgeModel"
              value={config.judgeModel}
              models={models}
              sameAsLabel="Same as builder"
              invalid={!!issueFor('judgeModel')}
              onChange={(v) => update({ judgeModel: v })}
            />
          </Field>
          <Field label="Effort" htmlFor="lc-rf-f-effort">
            <select
              id="lc-rf-f-effort"
              className="lc-rf-select"
              value={config.effort}
              onChange={(e) => update({ effort: e.target.value as ReinforceConfig['effort'] })}
            >
              {efforts.map((effort) => (
                <option key={effort} value={effort}>
                  {effortLabel(effort)}
                </option>
              ))}
            </select>
          </Field>
          <Field label="Context window" htmlFor="lc-rf-f-contextWindow">
            <select
              id="lc-rf-f-contextWindow"
              className="lc-rf-select"
              value={config.contextWindow}
              onChange={(e) => update({ contextWindow: Number(e.target.value) })}
            >
              {contextChoices.map((c) => (
                <option key={c.value} value={c.value} disabled={c.disabled}>
                  {c.label} tokens
                </option>
              ))}
            </select>
          </Field>
        </div>
        <Field label="Library (RAG)" optional hint="Your own documents for the builder to use: API docs, notes, examples.">
          <LibraryPicker
            value={config.libraryIds ?? []}
            onChange={(ids) => update({ libraryIds: ids })}
            placement="bottom-start"
            heading="Give the builder your Library"
            note="The builder gets the closest passages from the collections you tick with each task, and can search them for API docs, notes or examples."
          />
        </Field>
        <ModelFitNote model={builderInfo} contextWindow={config.contextWindow} />
        {builderInfo && !builderInfo.capabilities.tools && (
          <div className="lc-rf-callout is-warning" role="note">
            <TriangleAlert size={14} aria-hidden="true" />
            <span>
              {builderInfo.name} has no native tool calling, so the builder will be less reliable. Prefer a model from the
              “Native tool calling” group.
            </span>
          </div>
        )}
      </FormSection>

      <FormSection id="budget" n="05" title="Budget & stopping">
        <div className="lc-rf-grid lc-rf-grid-4">
          <Field label="Max iterations" htmlFor="lc-rf-f-maxIterations">
            <NumberInput
              id="lc-rf-f-maxIterations"
              value={config.maxIterations}
              min={REINFORCE_LIMITS.maxIterations.min}
              max={REINFORCE_LIMITS.maxIterations.max}
              onChange={(v) => update({ maxIterations: v })}
            />
          </Field>
          <Field label="Time budget (min)" htmlFor="lc-rf-f-maxMinutes" hint="Empty = no limit" error={issueFor('maxMinutes')}>
            <input
              id="lc-rf-f-maxMinutes"
              className="lc-rf-input lc-rf-num"
              type="number"
              inputMode="numeric"
              min={REINFORCE_LIMITS.maxMinutes.min}
              max={REINFORCE_LIMITS.maxMinutes.max}
              value={config.maxMinutes ?? ''}
              placeholder="No limit"
              onChange={(e) => update({ maxMinutes: e.target.value === '' ? null : Number(e.target.value) })}
            />
          </Field>
          <Field label="Patience" htmlFor="lc-rf-f-patience" hint="Iterations without improvement">
            <NumberInput
              id="lc-rf-f-patience"
              value={config.patience}
              min={REINFORCE_LIMITS.patience.min}
              max={REINFORCE_LIMITS.patience.max}
              onChange={(v) => update({ patience: v })}
            />
          </Field>
          <Field label="Steps per iteration" htmlFor="lc-rf-f-stepsPerIteration" hint="Builder model calls">
            <NumberInput
              id="lc-rf-f-stepsPerIteration"
              value={config.stepsPerIteration}
              min={REINFORCE_LIMITS.stepsPerIteration.min}
              max={REINFORCE_LIMITS.stepsPerIteration.max}
              onChange={(v) => update({ stepsPerIteration: v })}
            />
          </Field>
        </div>
        <Field
          label="Target score"
          htmlFor="lc-rf-f-targetScore"
          hint="The run completes when the best score reaches the target and every command check passes."
        >
          <div className="lc-rf-range">
            <input
              id="lc-rf-f-targetScore"
              type="range"
              min={REINFORCE_LIMITS.targetScore.min}
              max={REINFORCE_LIMITS.targetScore.max}
              step={1}
              value={config.targetScore}
              onChange={(e) => update({ targetScore: Number(e.target.value) })}
              style={{ ['--lc-rf-range-pct' as string]: `${config.targetScore}%` }}
            />
            <output className="lc-rf-range-value" htmlFor="lc-rf-f-targetScore">
              {formatScore(config.targetScore)}
            </output>
          </div>
        </Field>
      </FormSection>

      <FormSection id="safety" n="06" title="Safety & autonomy">
        <div className={clsx('lc-rf-autopilot', autopilot ? 'is-on' : 'is-off')}>
          <Toggle id="lc-rf-f-autopilot" checked={autopilot} onChange={(v) => update(autopilotPatch(v))} label="Autopilot" />
          <div className="lc-rf-yolo-text">
            <span className="lc-rf-yolo-title">
              <Zap size={11} aria-hidden="true" /> Autopilot
            </span>
            {autopilot ? (
              <p className="lc-rf-autopilot-on">
                <strong>Runs alone</strong> — {AUTOPILOT_EXPLANATION}. Failed iterations are retried with backoff and a
                fallback builder model; questions are answered automatically; YOLO stays on.
              </p>
            ) : (
              <p className="lc-rf-hint">
                Off: a failed iteration pauses the run, the builder waits for your answers and nothing resumes after a
                restart. Turning it on also turns YOLO on.
              </p>
            )}
          </div>
        </div>
        <div className={clsx('lc-rf-yolo', config.yolo ? 'is-on' : 'is-off')}>
          <Toggle id="lc-rf-f-yolo" checked={config.yolo} onChange={(v) => update(yoloPatch(config, v))} label="YOLO mode" danger />
          <div className="lc-rf-yolo-text">
            <span className="lc-rf-yolo-title">YOLO mode</span>
            {config.yolo ? (
              <p className="lc-rf-yolo-warning" role="note">
                <ShieldAlert size={15} aria-hidden="true" />
                <span>
                  <strong>Auto-approves every action, including commands and file changes, in this folder.</strong> The
                  builder runs unattended with full permissions. Only use it on a folder you can afford to lose or have
                  backed up.
                </span>
              </p>
            ) : (
              <p className="lc-rf-yolo-safe">
                <ShieldCheck size={15} aria-hidden="true" />
                <span>
                  File edits inside the folder are auto-approved. Commands and external network requests wait for your
                  approval in the run view.
                </span>
              </p>
            )}
          </div>
        </div>
        <div className="lc-rf-toggle-row">
          <Toggle id="lc-rf-f-keepBest" checked={config.keepBest} onChange={(v) => update({ keepBest: v })} label="Keep best" />
          <div>
            <span className="lc-rf-toggle-title">Keep best</span>
            <p className="lc-rf-hint">After a clear regression, reset the folder to the best iteration&apos;s commit.</p>
          </div>
        </div>
      </FormSection>

      <footer className="lc-rf-form-foot">
        {issues.length > 0 && (
          <ul className="lc-rf-issues" aria-label="Fix these first">
            {issues.map((issue) => (
              <li key={`${issue.field}:${issue.message}`}>
                <button type="button" className="lc-rf-link" onClick={() => focusField(issue.field)}>
                  {issue.message}
                </button>
              </li>
            ))}
          </ul>
        )}
        <div className="lc-rf-form-actions">
          <span className="lc-rf-form-summary">
            {config.checks.length} {config.checks.length === 1 ? 'check' : 'checks'} · up to {config.maxIterations}{' '}
            {config.maxIterations === 1 ? 'iteration' : 'iterations'} · target {formatScore(config.targetScore)}
          </span>
          {autopilot && (
            <span className="lc-rf-hud is-success" title={`Autopilot — ${AUTOPILOT_EXPLANATION}`}>
              Autopilot
            </span>
          )}
          {config.yolo && <span className="lc-rf-hud is-danger">YOLO on</span>}
          <button type="button" className="lc-rf-btn" onClick={() => void submit(false)} disabled={!!submitting}>
            {submitting === 'save' && <LoaderCircle size={13} className="lc-spin" aria-hidden="true" />}
            {editing ? 'Save changes' : 'Save as draft'}
          </button>
          <button type="button" className="lc-rf-btn lc-rf-btn-primary" onClick={() => void submit(true)} disabled={!!submitting}>
            {submitting === 'start' && <LoaderCircle size={13} className="lc-spin" aria-hidden="true" />}
            {editing ? 'Save & start' : 'Start run'}
            <span className="lc-rf-arrow" aria-hidden="true" />
          </button>
        </div>
      </footer>
    </form>
  );
}
