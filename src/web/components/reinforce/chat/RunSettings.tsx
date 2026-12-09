import { useMemo, useState } from 'react';
import { clsx } from 'clsx';
import { LoaderCircle, ShieldAlert, ShieldCheck, TriangleAlert, WandSparkles, Zap } from 'lucide-react';
import type { ModelInfo, ReinforceConfig, ReinforceRun } from '../../../../shared/protocol';
import type { EnvironmentProcessSpec, LiveConfig } from '../../../../shared/reinforce';
import { errorMessage } from '../../../lib/format';
import { useReinforce } from '../../../state/reinforceStore';
import { useApp } from '../../../state/store';
import { contextWindowChoices, effortLabel } from '../../conversation/composerLogic';
import { ChecksEditor } from '../ChecksEditor';
import { ConfirmModal } from '../ConfirmModal';
import { FolderField } from '../FolderField';
import { LibraryPicker } from '../../conversation/LibraryPicker';
import { Field, FormSection, ModelFitNote, ModelSelect, NumberInput, OptionalNumberInput, Toggle } from '../formParts';
import {
  FEED_KIND_INFO,
  LIVE_LIMITS,
  POLICY_KIND_INFO,
  REWARD_MODE_INFO,
  RUNTIME_INFO,
  describeFeed,
  learnTriggerText,
  validateRules,
} from '../live/liveLogic';
import { BaseFactsEditor } from '../live/BaseFactsEditor';
import { BASE_LOCK_LABEL, baseLockOn } from '../live/baseLogic';
import { DataSourcesEditor, HistoryEditor } from '../live/DataSourcesEditor';
import { DerivedRulesCard, RewardAuditLine } from '../live/RewardRulesPanel';
import { RulesEditor } from '../live/RulesEditor';
import {
  REINFORCE_LIMITS,
  effortChoices,
  formatScore,
  mergeSuggestion,
  normalizeConfig,
  runKind,
  validateConfig,
} from '../reinforceLogic';
import { AUTOPILOT_EXPLANATION, autopilotOn, autopilotPatch, retryFailures, yoloPatch } from './autopilotLogic';
import { EnvironmentEditor } from './EnvironmentEditor';
import { applyEdits, editedKeys, fieldAvailability, fieldLabel, fullDateTime } from './threadLogic';

type Edit = (patch: Partial<ReinforceConfig>) => void;
type EditLive = (patch: Partial<LiveConfig>) => void;

interface FormProps {
  run: ReinforceRun;
  config: ReinforceConfig;
  models: ModelInfo[];
  edit: Edit;
  /** Why a field is locked in the run's status (null = editable) */
  lock: (key: string) => string | null;
  /** 'is-changed' for fields with unsaved edits */
  mark: (key: string) => string | undefined;
}

function fid(key: string): string {
  return `lc-rf-s-${key.replace(/\./g, '-')}`;
}

/**
 * SETTINGS tab of a run chat: the full config form (goal runs: the new-run form's sections; LIVE runs: the wizard's
 * steps as sections). Fields the run's status doesn't allow are locked with the reason; SAVE sends a PATCH of the
 * changed fields only.
 */
export function RunSettings({ run }: { run: ReinforceRun }) {
  const edits = useReinforce((s) => s.edits[run.id]);
  const saveError = useReinforce((s) => s.saveErrors[run.id]);
  const busy = useReinforce((s) => s.busy[run.id]);
  const models = useApp((s) => s.models);
  const config = useMemo(() => applyEdits(run.config, edits), [run.config, edits]);
  const keys = useMemo(() => editedKeys(run.config, edits), [run.config, edits]);
  const kind = runKind(run);
  const store = useReinforce.getState;

  const changed = new Set(keys);
  const props: FormProps = {
    run,
    config,
    models,
    edit: (patch) => store().editConfig(run.id, patch),
    lock: (key) => fieldAvailability(run.status, key).reason,
    mark: (key) => (changed.has(key) ? 'is-changed' : undefined),
  };

  return (
    <div className="lc-rf-settings">
      {run.status === 'running' ? (
        <div className="lc-rf-callout is-info" role="note">
          <span>
            {kind === 'live'
              ? 'Changes apply at the next tick or improvement cycle.'
              : 'Changes apply at the next iteration.'}{' '}
            Locked fields need a pause.
          </span>
        </div>
      ) : run.status !== 'draft' ? (
        <p className="lc-rf-settings-note">
          The project folder{kind === 'live' ? ', data source and runtime are' : ' is'} fixed for this run. Duplicate it to
          change {kind === 'live' ? 'them' : 'it'}.
        </p>
      ) : null}

      {kind === 'live' ? (
        config.live ? (
          <LiveSettings {...props} editLive={(patch) => store().editLive(run.id, patch)} />
        ) : (
          <div className="lc-rf-callout is-error" role="alert">
            <TriangleAlert size={14} aria-hidden="true" />
            <span>This LIVE run has no live configuration. Delete it and create a new one.</span>
          </div>
        )
      ) : (
        <GoalSettings {...props} />
      )}

      <footer className={clsx('lc-rf-settings-save', keys.length > 0 && 'is-dirty')}>
        {saveError && (
          <p className="lc-rf-field-error" role="alert">
            {saveError}
          </p>
        )}
        <div className="lc-rf-settings-save-row">
          <span className="lc-rf-settings-count" title={keys.map(fieldLabel).join(', ') || undefined}>
            {keys.length === 0 ? 'No unsaved changes' : `${keys.length} unsaved ${keys.length === 1 ? 'change' : 'changes'}`}
          </span>
          <button
            type="button"
            className="lc-rf-btn lc-rf-btn-sm lc-rf-btn-ghost"
            disabled={keys.length === 0 || busy === 'update'}
            onClick={() => store().discardEdits(run.id)}
          >
            Discard
          </button>
          <button
            type="button"
            className="lc-rf-btn lc-rf-btn-sm lc-rf-btn-primary"
            disabled={keys.length === 0 || !!busy}
            onClick={() => void store().saveEdits(run.id)}
          >
            {busy === 'update' && <LoaderCircle size={12} className="lc-spin" aria-hidden="true" />}
            Save
            <span className="lc-rf-arrow" aria-hidden="true" />
          </button>
        </div>
      </footer>
    </div>
  );
}

// ───────────────────────────── shared sections ─────────────────────────────

function ModelFields({ config, models, edit, lock, mark, stepsLabel }: FormProps & { stepsLabel: string }) {
  const builderInfo = models.find((m) => m.name === config.builderModel) ?? null;
  const efforts = effortChoices(builderInfo);
  const contextChoices = contextWindowChoices(builderInfo?.contextLength ?? null, config.contextWindow);
  return (
    <>
      <div className="lc-rf-grid lc-rf-grid-2">
        <Field label="Builder model" htmlFor={fid('builderModel')} locked={lock('builderModel')} className={mark('builderModel')}>
          <ModelSelect
            id={fid('builderModel')}
            value={config.builderModel || null}
            models={models}
            disabled={!!lock('builderModel')}
            onChange={(v) => edit({ builderModel: v ?? '' })}
          />
        </Field>
        <Field label="Judge model" htmlFor={fid('judgeModel')} locked={lock('judgeModel')} className={mark('judgeModel')}>
          <ModelSelect
            id={fid('judgeModel')}
            value={config.judgeModel}
            models={models}
            sameAsLabel="Same as builder"
            disabled={!!lock('judgeModel')}
            onChange={(v) => edit({ judgeModel: v })}
          />
        </Field>
        <Field label="Effort" htmlFor={fid('effort')} locked={lock('effort')} className={mark('effort')}>
          <select
            id={fid('effort')}
            className="lc-rf-select"
            value={config.effort}
            disabled={!!lock('effort')}
            onChange={(e) => edit({ effort: e.target.value as ReinforceConfig['effort'] })}
          >
            {efforts.map((effort) => (
              <option key={effort} value={effort}>
                {effortLabel(effort)}
              </option>
            ))}
          </select>
        </Field>
        <Field label="Context window" htmlFor={fid('contextWindow')} locked={lock('contextWindow')} className={mark('contextWindow')}>
          <select
            id={fid('contextWindow')}
            className="lc-rf-select"
            value={config.contextWindow}
            disabled={!!lock('contextWindow')}
            onChange={(e) => edit({ contextWindow: Number(e.target.value) })}
          >
            {contextChoices.map((c) => (
              <option key={c.value} value={c.value} disabled={c.disabled}>
                {c.label} tokens
              </option>
            ))}
          </select>
        </Field>
        <Field
          label={stepsLabel}
          htmlFor={fid('stepsPerIteration')}
          hint="Builder model calls"
          locked={lock('stepsPerIteration')}
          className={mark('stepsPerIteration')}
        >
          <NumberInput
            id={fid('stepsPerIteration')}
            value={config.stepsPerIteration}
            min={REINFORCE_LIMITS.stepsPerIteration.min}
            max={REINFORCE_LIMITS.stepsPerIteration.max}
            disabled={!!lock('stepsPerIteration')}
            onChange={(v) => edit({ stepsPerIteration: v })}
          />
        </Field>
        <Field label="Time budget (min)" htmlFor={fid('maxMinutes')} hint="Empty = no limit" locked={lock('maxMinutes')} className={mark('maxMinutes')}>
          <OptionalNumberInput
            id={fid('maxMinutes')}
            value={config.maxMinutes}
            min={REINFORCE_LIMITS.maxMinutes.min}
            max={REINFORCE_LIMITS.maxMinutes.max}
            placeholder="No limit"
            disabled={!!lock('maxMinutes')}
            onChange={(v) => edit({ maxMinutes: v })}
          />
        </Field>
      </div>
      <Field
        label="Library (RAG)"
        optional
        hint="Your own documents for the builder to use. Changes apply from the next iteration."
        locked={lock('libraryIds')}
        className={mark('libraryIds')}
      >
        <LibraryPicker
          value={config.libraryIds ?? []}
          onChange={(ids) => edit({ libraryIds: ids })}
          placement="bottom-start"
          disabled={!!lock('libraryIds')}
          heading="Give the builder your Library"
          note="The builder gets the closest passages from the collections you tick with each task, and can search them for API docs, notes or examples."
        />
      </Field>
      <ModelFitNote model={builderInfo} contextWindow={config.contextWindow} />
      {builderInfo && !builderInfo.capabilities.tools && (
        <div className="lc-rf-callout is-warning" role="note">
          <TriangleAlert size={14} aria-hidden="true" />
          <span>{builderInfo.name} has no native tool calling, so the builder will be less reliable.</span>
        </div>
      )}
    </>
  );
}

function YoloField({ config, edit, lock, mark, live }: FormProps & { live: boolean }) {
  return (
    <div className={clsx('lc-rf-yolo', config.yolo ? 'is-on' : 'is-off', mark('yolo'))}>
      <Toggle
        id={fid('yolo')}
        checked={config.yolo}
        onChange={(v) => edit(yoloPatch(config, v))}
        label="YOLO mode"
        danger
        disabled={!!lock('yolo')}
      />
      <div className="lc-rf-yolo-text">
        <span className="lc-rf-yolo-title">YOLO mode</span>
        {config.yolo ? (
          <p className="lc-rf-yolo-warning" role="note">
            <ShieldAlert size={15} aria-hidden="true" />
            <span>
              <strong>Auto-approves every builder action, including commands and file changes, in this folder.</strong>
              {live ? ' It never enables live actions of the policy.' : ''}
            </span>
          </p>
        ) : (
          <p className="lc-rf-yolo-safe">
            <ShieldCheck size={15} aria-hidden="true" />
            <span>File edits are auto-approved. Commands wait for your approval in this chat.</span>
          </p>
        )}
      </div>
    </div>
  );
}

/**
 * AUTOPILOT (§13): a hot field — never waits for the user, retries failed cycles with backoff and a fallback builder
 * model, self-heals the feed / environment, resumes after the app restarts; only STOP ends it. Needs YOLO.
 */
function AutopilotField({ run, config, edit, lock, mark }: FormProps) {
  const on = autopilotOn(config);
  const state = run.autopilotState ?? null;
  const failures = retryFailures(state);
  const facts: string[] = [];
  if (state?.fallbackBuilderModel) facts.push(`builder switched to ${state.fallbackBuilderModel} after repeated model failures`);
  if (state?.lastSelfHealAt) facts.push(`last self-heal ${fullDateTime(state.lastSelfHealAt)}${state.lastSelfHealText ? ` — ${state.lastSelfHealText}` : ''}`);
  if (state?.resumedOnBootAt) facts.push(`resumed by itself after an app restart ${fullDateTime(state.resumedOnBootAt)}`);
  if (failures > 0 && state?.nextRetryAt) facts.push(`${failures} consecutive failed ${failures === 1 ? 'attempt' : 'attempts'} — next retry ${fullDateTime(state.nextRetryAt)}`);
  return (
    <div className={clsx('lc-rf-autopilot', on ? 'is-on' : 'is-off', mark('autopilot'))} data-testid="autopilot-field">
      <Toggle id={fid('autopilot')} checked={on} onChange={(v) => edit(autopilotPatch(v))} label="Autopilot" disabled={!!lock('autopilot')} />
      <div className="lc-rf-yolo-text">
        <span className="lc-rf-yolo-title">
          <Zap size={11} aria-hidden="true" /> Autopilot
        </span>
        {on ? (
          <p className="lc-rf-autopilot-on">
            <strong>Runs alone</strong> — {AUTOPILOT_EXPLANATION}. Questions from the builder are answered automatically
            and YOLO stays on.
          </p>
        ) : (
          <p className="lc-rf-hint">
            Off: a failed setup, cycle or iteration pauses the run, the builder waits for your answers and nothing
            resumes after a restart. Turning it on also turns YOLO on.
          </p>
        )}
        {facts.length > 0 && (
          <ul className="lc-rf-bullets lc-rf-autopilot-facts">
            {facts.map((f) => (
              <li key={f}>{f}</li>
            ))}
          </ul>
        )}
      </div>
    </div>
  );
}

const NO_ENVIRONMENT: EnvironmentProcessSpec[] = [];

/** Managed environment processes (§11.2): a hot field, editable while the run is running. */
function EnvironmentSection({ run, config, edit, lock, mark, n }: FormProps & { n: string }) {
  const specs = config.environment ?? NO_ENVIRONMENT;
  const locked = lock('environment');
  return (
    <FormSection
      id="s-environment"
      n={n}
      title="Environment"
      optional
      hint="Programs the run needs, e.g. the local server its feed or checks talk to. The run starts them, waits until they are ready, restarts them when they crash and shows their output in CONSOLES."
    >
      {locked && <p className="lc-rf-hint">{locked}.</p>}
      {run.status === 'running' && !locked && <p className="lc-rf-hint">Saved changes apply while the run keeps running.</p>}
      <div className={mark('environment')}>
        <EnvironmentEditor
          specs={specs}
          disabled={!!locked}
          idPrefix={fid('environment')}
          // Removing the last process of a run that never had an environment is no change at all.
          onChange={(next) => edit({ environment: next.length === 0 && run.config.environment === undefined ? undefined : next })}
        />
      </div>
    </FormSection>
  );
}

// ───────────────────────────── goal runs ─────────────────────────────

function GoalSettings(props: FormProps) {
  const { run, config, models, edit, lock, mark } = props;
  const [suggesting, setSuggesting] = useState(false);
  const [note, setNote] = useState<{ level: 'info' | 'error'; text: string } | null>(null);
  const workspaceLock = lock('workspace');
  const canSuggest = config.goal.trim() !== '' && config.workspace.trim() !== '' && !lock('checks');
  const checkIssues = useMemo(
    () => validateConfig(normalizeConfig(config), models).filter((i) => i.field.startsWith('check')),
    [config, models],
  );

  const suggest = async () => {
    if (!canSuggest || suggesting) return;
    setSuggesting(true);
    setNote(null);
    try {
      const result = await useReinforce.getState().suggest({ workspace: config.workspace.trim(), goal: config.goal.trim() });
      const state = useReinforce.getState();
      const latest = state.runs[run.id];
      if (!latest) return;
      state.editConfig(run.id, mergeSuggestion(applyEdits(latest.config, state.edits[run.id]), result));
      const count = Array.isArray(result.checks) ? result.checks.length : 0;
      setNote({
        level: 'info',
        text: count > 0 ? `${count} ${count === 1 ? 'check' : 'checks'} suggested. Review them, then save.` : 'No checks could be derived from this folder.',
      });
    } catch (err) {
      setNote({ level: 'error', text: `Couldn't suggest checks: ${errorMessage(err)}` });
    } finally {
      setSuggesting(false);
    }
  };

  return (
    <>
      <FormSection id="s-goal" n="01" title="Goal">
        <Field label="Goal" htmlFor={fid('goal')} locked={lock('goal')} className={mark('goal')}>
          <textarea
            id={fid('goal')}
            className="lc-rf-textarea"
            rows={4}
            value={config.goal}
            disabled={!!lock('goal')}
            placeholder="What the builder works toward every iteration"
            onChange={(e) => edit({ goal: e.target.value })}
          />
        </Field>
        <Field
          label="Success criteria"
          htmlFor={fid('successCriteria')}
          hint="How the judge decides the goal is met."
          locked={lock('successCriteria')}
          className={mark('successCriteria')}
        >
          <textarea
            id={fid('successCriteria')}
            className="lc-rf-textarea"
            rows={3}
            value={config.successCriteria}
            disabled={!!lock('successCriteria')}
            placeholder="All tests pass; no console errors; works at 375 px width."
            onChange={(e) => edit({ successCriteria: e.target.value })}
          />
        </Field>
        <Field label="Project folder" htmlFor={fid('workspace')} locked={workspaceLock} className={mark('workspace')}>
          {workspaceLock ? (
            <div className="lc-rf-readonly lc-rf-mono" title={config.workspace}>
              {config.workspace || '—'}
            </div>
          ) : (
            <FolderField id={fid('workspace')} value={config.workspace} newFolderGoal={config.goal} onChange={(path) => edit({ workspace: path })} />
          )}
        </Field>
      </FormSection>

      <FormSection
        id="s-checks"
        n="02"
        title="Checks"
        hint="Every iteration is scored by these checks (weighted mean, 0–100)."
        aside={
          <button
            type="button"
            className="lc-rf-btn lc-rf-btn-sm"
            onClick={() => void suggest()}
            disabled={!canSuggest || suggesting}
            title={canSuggest ? 'Inspect the folder and suggest checks for this goal' : 'Needs a goal and a project folder'}
          >
            {suggesting ? <LoaderCircle size={12} className="lc-spin" aria-hidden="true" /> : <WandSparkles size={12} aria-hidden="true" />}
            {suggesting ? 'Suggesting…' : 'Suggest'}
          </button>
        }
      >
        {note && (
          <div className={clsx('lc-rf-callout', note.level === 'error' ? 'is-error' : 'is-info')} role="status">
            <span>{note.text}</span>
          </div>
        )}
        <div className={mark('checks')}>
          <ChecksEditor
            checks={config.checks}
            onChange={(checks) => edit({ checks })}
            issues={checkIssues}
            appUrl={config.appUrl?.trim() ? config.appUrl.trim() : null}
          />
        </div>
      </FormSection>

      <FormSection id="s-app" n="03" title="App" optional hint="Started before HTTP and browser checks. URLs can use {appUrl}.">
        <div className="lc-rf-grid lc-rf-grid-3">
          <Field label="Start command" htmlFor={fid('appStartCommand')} locked={lock('appStartCommand')} className={mark('appStartCommand')}>
            <input
              id={fid('appStartCommand')}
              className="lc-rf-input lc-rf-mono"
              value={config.appStartCommand ?? ''}
              placeholder="npm run dev"
              spellCheck={false}
              autoComplete="off"
              disabled={!!lock('appStartCommand')}
              onChange={(e) => edit({ appStartCommand: e.target.value })}
            />
          </Field>
          <Field label="App URL" htmlFor={fid('appUrl')} locked={lock('appUrl')} className={mark('appUrl')}>
            <input
              id={fid('appUrl')}
              className="lc-rf-input lc-rf-mono"
              value={config.appUrl ?? ''}
              placeholder="http://localhost:5173"
              spellCheck={false}
              autoComplete="off"
              disabled={!!lock('appUrl')}
              onChange={(e) => edit({ appUrl: e.target.value })}
            />
          </Field>
          <Field label="Ready when output contains" htmlFor={fid('appReadyPattern')} locked={lock('appReadyPattern')} className={mark('appReadyPattern')}>
            <input
              id={fid('appReadyPattern')}
              className="lc-rf-input lc-rf-mono"
              value={config.appReadyPattern ?? ''}
              placeholder="Local:"
              spellCheck={false}
              autoComplete="off"
              disabled={!!lock('appReadyPattern')}
              onChange={(e) => edit({ appReadyPattern: e.target.value })}
            />
          </Field>
        </div>
      </FormSection>

      <EnvironmentSection {...props} n="04" />

      <FormSection id="s-models" n="05" title="Models" hint="The builder writes the code. The judge plans, scores and reflects.">
        <ModelFields {...props} stepsLabel="Steps per iteration" />
      </FormSection>

      <FormSection id="s-budget" n="06" title="Stopping">
        <div className="lc-rf-grid lc-rf-grid-2">
          <Field label="Max iterations" htmlFor={fid('maxIterations')} locked={lock('maxIterations')} className={mark('maxIterations')}>
            <NumberInput
              id={fid('maxIterations')}
              value={config.maxIterations}
              min={REINFORCE_LIMITS.maxIterations.min}
              max={REINFORCE_LIMITS.maxIterations.max}
              disabled={!!lock('maxIterations')}
              onChange={(v) => edit({ maxIterations: v })}
            />
          </Field>
          <Field
            label="Patience"
            htmlFor={fid('patience')}
            hint="Iterations without improvement"
            locked={lock('patience')}
            className={mark('patience')}
          >
            <NumberInput
              id={fid('patience')}
              value={config.patience}
              min={REINFORCE_LIMITS.patience.min}
              max={REINFORCE_LIMITS.patience.max}
              disabled={!!lock('patience')}
              onChange={(v) => edit({ patience: v })}
            />
          </Field>
        </div>
        <Field
          label="Target score"
          htmlFor={fid('targetScore')}
          hint="Completes when the best score reaches the target and every command check passes."
          locked={lock('targetScore')}
          className={mark('targetScore')}
        >
          <div className="lc-rf-range">
            <input
              id={fid('targetScore')}
              type="range"
              min={REINFORCE_LIMITS.targetScore.min}
              max={REINFORCE_LIMITS.targetScore.max}
              step={1}
              value={config.targetScore}
              disabled={!!lock('targetScore')}
              onChange={(e) => edit({ targetScore: Number(e.target.value) })}
              style={{ ['--lc-rf-range-pct' as string]: `${config.targetScore}%` }}
            />
            <output className="lc-rf-range-value" htmlFor={fid('targetScore')}>
              {formatScore(config.targetScore)}
            </output>
          </div>
        </Field>
      </FormSection>

      <FormSection id="s-safety" n="07" title="Safety & autonomy">
        <AutopilotField {...props} />
        <YoloField {...props} live={false} />
        <div className={clsx('lc-rf-toggle-row', mark('keepBest'))}>
          <Toggle
            id={fid('keepBest')}
            checked={config.keepBest}
            onChange={(v) => edit({ keepBest: v })}
            label="Keep best"
            disabled={!!lock('keepBest')}
          />
          <div>
            <span className="lc-rf-toggle-title">Keep best</span>
            <p className="lc-rf-hint">After a clear regression, reset the folder to the best iteration&apos;s commit.</p>
          </div>
        </div>
      </FormSection>
    </>
  );
}

// ───────────────────────────── LIVE runs ─────────────────────────────

function LiveSettings(props: FormProps & { editLive: EditLive }) {
  const { run, config, models, lock, mark, editLive } = props;
  const live = config.live as LiveConfig;
  const [confirmLive, setConfirmLive] = useState(false);
  const L = LIVE_LIMITS;
  const feedInfo = FEED_KIND_INFO[live.feed.kind];
  const ruleIssues = useMemo(() => validateRules(live.rewardRules), [live.rewardRules]);
  const holdout = Math.max(1, Math.round(live.evaluationWindow * 0.2));
  const k = (field: keyof LiveConfig) => `live.${field}`;
  const locked = (field: keyof LiveConfig) => lock(k(field));
  // §13.1.6: the reward module's REWARD_DELAY_STEPS wins unless the user switched to a manual delay.
  const delayAuto = live.rewardDelayAuto !== false;
  const declared = run.autopilotState?.declaredRewardDelay;
  const declaredDelay = typeof declared === 'number' && Number.isFinite(declared) ? declared : null;

  return (
    <>
      <FormSection
        id="s-base"
        n="01"
        title="Base"
        hint="The fixed ground every policy version works from: the mission, the round limits, the facts the run looked up and the reward rules (Rewards). While it is locked the run only proposes changes — approve or reject them on the dashboard (Base → Proposed changes)."
      >
        <Field
          label="Mission"
          htmlFor={fid(k('mission'))}
          hint="What the policy must always do — the run drafts it from your description at setup; edit it any time."
          optional
          locked={locked('mission')}
          className={mark(k('mission'))}
        >
          <textarea
            id={fid(k('mission'))}
            className="lc-rf-textarea"
            rows={4}
            maxLength={L.missionChars}
            value={live.mission ?? ''}
            placeholder="Drafted at setup from your description"
            disabled={!!locked('mission')}
            onChange={(e) => editLive({ mission: e.target.value || null })}
          />
        </Field>
        <div className="lc-rf-grid lc-rf-grid-2">
          <Field
            label="Round length (s)"
            htmlFor={fid(k('episodeSeconds'))}
            hint="one round / episode of the market (e.g. 300 for a 5-minute market); empty = none"
            optional
            locked={locked('episodeSeconds')}
            className={mark(k('episodeSeconds'))}
          >
            <OptionalNumberInput
              id={fid(k('episodeSeconds'))}
              value={live.episodeSeconds ?? null}
              min={L.episodeSeconds.min}
              max={L.episodeSeconds.max}
              placeholder="None"
              disabled={!!locked('episodeSeconds')}
              onChange={(v) => editLive({ episodeSeconds: v })}
            />
          </Field>
          <Field
            label="Max entries per round"
            htmlFor={fid(k('maxEntriesPerEpisode'))}
            hint="how many times the policy may open a position per round; the harness blocks orders above ~3× this per round length as a safety net"
            optional
            locked={locked('maxEntriesPerEpisode')}
            className={mark(k('maxEntriesPerEpisode'))}
          >
            <OptionalNumberInput
              id={fid(k('maxEntriesPerEpisode'))}
              value={live.maxEntriesPerEpisode ?? null}
              min={L.maxEntriesPerEpisode.min}
              max={L.maxEntriesPerEpisode.max}
              placeholder="No limit"
              disabled={!!locked('maxEntriesPerEpisode')}
              onChange={(v) => editLive({ maxEntriesPerEpisode: v })}
            />
          </Field>
        </div>
        <Field
          label="Base facts"
          hint="What the run looked up in the project docs and the data (✓ confirmed, ? unconfirmed). Rows you edit or add become yours."
          locked={locked('baseFacts')}
          className={mark(k('baseFacts'))}
        >
          <BaseFactsEditor facts={live.baseFacts ?? []} onChange={(baseFacts) => editLive({ baseFacts })} disabled={!!locked('baseFacts')} />
        </Field>
        <div className={clsx('lc-rf-toggle-row', mark(k('baseLocked')))}>
          <Toggle
            id={fid(k('baseLocked'))}
            checked={baseLockOn(live)}
            onChange={(v) => editLive({ baseLocked: v })}
            label={BASE_LOCK_LABEL}
            disabled={!!locked('baseLocked')}
          />
          <div>
            <span className="lc-rf-toggle-title">{BASE_LOCK_LABEL}</span>
            <p className="lc-rf-hint">
              When the reward audit, the data check or the run operator want to change the base, they record a proposal and
              the run keeps working with the current base. Every applied change is kept in the change log. Off: the run
              may change the base itself (still logged).
            </p>
          </div>
        </div>
      </FormSection>

      <FormSection id="s-objective" n="02" title="Objective">
        <Field label="Learn how to … best" htmlFor={fid(k('objective'))} locked={locked('objective')} className={mark(k('objective'))}>
          <textarea
            id={fid(k('objective'))}
            className="lc-rf-textarea"
            rows={3}
            maxLength={L.objectiveChars}
            value={live.objective}
            disabled={!!locked('objective')}
            onChange={(e) => editLive({ objective: e.target.value })}
          />
        </Field>
      </FormSection>

      <FormSection id="s-data" n="03" title="Data">
        <Field label="Source" locked={locked('feed')}>
          <div className="lc-rf-readonly">
            <span className="lc-rf-readonly-kind">{feedInfo?.label ?? live.feed.kind}</span>
            <span className="lc-rf-mono">{describeFeed(live.feed)}</span>
          </div>
        </Field>
        {run.status === 'draft' && (
          <button
            type="button"
            className="lc-rf-btn lc-rf-btn-sm lc-rf-settings-link"
            onClick={() => useReinforce.getState().openLiveWizard({ runId: run.id, config, title: run.title })}
          >
            Edit the data source in the LIVE wizard
            <span className="lc-rf-arrow" aria-hidden="true" />
          </button>
        )}
        <Field
          label={feedInfo?.intervalLabel ?? 'Interval (s)'}
          htmlFor={fid(k('intervalSeconds'))}
          hint={feedInfo?.intervalHint}
          locked={locked('intervalSeconds')}
          className={mark(k('intervalSeconds'))}
        >
          <NumberInput
            id={fid(k('intervalSeconds'))}
            integer={false}
            step={0.1}
            value={live.intervalSeconds}
            min={L.intervalSeconds.min}
            max={L.intervalSeconds.max}
            disabled={!!locked('intervalSeconds')}
            onChange={(v) => editLive({ intervalSeconds: v })}
          />
        </Field>
        <Field
          label="Data sources"
          hint="Extra data the run polls on its own cadence and merges into every observation under context.<id> (+ context.<id>_at): key-less APIs from the catalogue or any http JSON / RSS URL. Applies at the next tick."
          optional
          locked={locked('dataSources')}
          className={mark(k('dataSources'))}
        >
          <DataSourcesEditor
            idPrefix={fid(k('dataSources'))}
            sources={live.dataSources ?? []}
            onChange={(dataSources) => editLive({ dataSources: dataSources.length ? dataSources : null })}
            disabled={!!locked('dataSources')}
          />
        </Field>
        <Field
          label="Old data"
          hint="Folders or files of past rounds / bets. The run measures them for its starting point (which signals tell, how the price is calibrated) and re-measures them with its own rounds in every improvement cycle."
          optional
          locked={locked('history')}
          className={mark(k('history'))}
        >
          <HistoryEditor
            idPrefix={fid(k('history'))}
            sources={live.history ?? []}
            onChange={(history) => editLive({ history: history.length ? history : null })}
            disabled={!!locked('history')}
          />
        </Field>
      </FormSection>

      <EnvironmentSection {...props} n="04" />

      <FormSection
        id="s-rewards"
        n="05"
        title="Rewards"
        hint="Leave the list empty and the run works the rules out from your objective and the project. Weight changes apply to the next steps; new, reworded or differently measured rules regenerate the reward function in the next cycle."
      >
        <DerivedRulesCard run={run} />
        <div className={mark(k('rewardRules'))}>
          <RulesEditor
            rules={live.rewardRules}
            onChange={(rewardRules) => editLive({ rewardRules })}
            issueFor={(field) => ruleIssues.find((i) => i.field === field)?.message ?? null}
            disabled={!!locked('rewardRules')}
          />
        </div>
        {ruleIssues
          .filter((i) => i.field === 'rules')
          .map((i) => (
            <p key={i.message} className="lc-rf-field-error" role="alert">
              {i.message}
            </p>
          ))}
        <RewardAuditLine run={run} />
        <div className="lc-rf-grid lc-rf-grid-2">
          <Field
            label="Reward mode"
            htmlFor={fid(k('rewardMode'))}
            hint={REWARD_MODE_INFO[live.rewardMode]?.description}
            locked={locked('rewardMode')}
            className={mark(k('rewardMode'))}
          >
            <select
              id={fid(k('rewardMode'))}
              className="lc-rf-select"
              value={live.rewardMode}
              disabled={!!locked('rewardMode')}
              onChange={(e) => editLive({ rewardMode: e.target.value as LiveConfig['rewardMode'] })}
            >
              {(Object.keys(REWARD_MODE_INFO) as LiveConfig['rewardMode'][]).map((mode) => (
                <option key={mode} value={mode}>
                  {REWARD_MODE_INFO[mode].label}
                </option>
              ))}
            </select>
          </Field>
          <Field
            label="Reward delay"
            hint={
              delayAuto
                ? 'The reward module declares REWARD_DELAY_STEPS (e.g. settlement minutes later) and the engine uses it.'
                : "Steps until an action's outcome is known."
            }
            locked={locked('rewardDelayAuto')}
            className={mark(k('rewardDelayAuto'))}
          >
            <div className="lc-rf-kindtoggle is-wide" role="radiogroup" aria-label="Reward delay">
              <button
                type="button"
                role="radio"
                aria-checked={delayAuto}
                className={clsx('lc-rf-kindtoggle-btn', delayAuto && 'is-on')}
                disabled={!!locked('rewardDelayAuto')}
                onClick={() => editLive({ rewardDelayAuto: true })}
              >
                Auto
              </button>
              <button
                type="button"
                role="radio"
                aria-checked={!delayAuto}
                className={clsx('lc-rf-kindtoggle-btn', !delayAuto && 'is-on')}
                disabled={!!locked('rewardDelayAuto')}
                onClick={() => editLive({ rewardDelayAuto: false })}
              >
                Manual
              </button>
            </div>
          </Field>
          {delayAuto ? (
            <Field label="Declared by reward module" hint={declaredDelay === null ? `Until it declares one, ${live.rewardDelaySteps} ${live.rewardDelaySteps === 1 ? 'step' : 'steps'} from the manual setting apply.` : 'Read-only: reported by the reward module when it started.'}>
              <div className="lc-rf-readonly lc-rf-mono" data-testid="declared-reward-delay">
                {declaredDelay === null ? 'not declared yet' : `${declaredDelay} ${declaredDelay === 1 ? 'step' : 'steps'}`}
              </div>
            </Field>
          ) : (
            <Field
              label="Reward delay (steps)"
              htmlFor={fid(k('rewardDelaySteps'))}
              hint="Steps until an action's outcome is known."
              locked={locked('rewardDelaySteps')}
              className={mark(k('rewardDelaySteps'))}
            >
              <NumberInput
                id={fid(k('rewardDelaySteps'))}
                value={live.rewardDelaySteps}
                min={L.rewardDelaySteps.min}
                max={L.rewardDelaySteps.max}
                disabled={!!locked('rewardDelaySteps')}
                onChange={(v) => editLive({ rewardDelaySteps: v })}
              />
            </Field>
          )}
        </div>
        <div className={clsx('lc-rf-toggle-row', mark(k('resetBudgetOnNewChampion')))}>
          <Toggle
            id={fid(k('resetBudgetOnNewChampion'))}
            checked={live.resetBudgetOnNewChampion !== false}
            onChange={(v) => editLive({ resetBudgetOnNewChampion: v })}
            label="Reset the paper budget when a new version takes over"
            disabled={!!locked('resetBudgetOnNewChampion')}
          />
          <div>
            <span className="lc-rf-toggle-title">Reset the paper budget when a new version takes over</span>
            <p className="lc-rf-hint">
              Every policy version starts from the same bankroll, so versions are compared fairly. Uses the reset() of the
              environment interface; the dashboard can also reset it any time.
            </p>
          </div>
        </div>
        <div className="lc-rf-grid lc-rf-grid-2">
          <Field
            label="Reset budget to ($)"
            htmlFor={fid(k('budgetCash'))}
            hint="Empty = the environment's default."
            optional
            locked={locked('budgetCash')}
            className={mark(k('budgetCash'))}
          >
            <OptionalNumberInput
              id={fid(k('budgetCash'))}
              integer={false}
              value={live.budgetCash ?? null}
              min={L.budgetCash.min}
              max={L.budgetCash.max}
              placeholder="Environment default"
              disabled={!!locked('budgetCash')}
              onChange={(v) => editLive({ budgetCash: v })}
            />
          </Field>
        </div>
      </FormSection>

      <FormSection id="s-policy" n="06" title="Policy">
        <div className="lc-rf-grid lc-rf-grid-2">
          <Field
            label="Policy kind"
            htmlFor={fid(k('policyKind'))}
            hint={POLICY_KIND_INFO[live.policyKind]?.description}
            locked={locked('policyKind')}
            className={mark(k('policyKind'))}
          >
            <select
              id={fid(k('policyKind'))}
              className="lc-rf-select"
              value={live.policyKind}
              disabled={!!locked('policyKind')}
              onChange={(e) => editLive({ policyKind: e.target.value as LiveConfig['policyKind'] })}
            >
              {(Object.keys(POLICY_KIND_INFO) as LiveConfig['policyKind'][]).map((kind) => (
                <option key={kind} value={kind}>
                  {POLICY_KIND_INFO[kind].label}
                </option>
              ))}
            </select>
          </Field>
          <Field
            label="Runtime"
            htmlFor={fid(k('runtime'))}
            hint={RUNTIME_INFO[live.runtime]?.description}
            locked={locked('runtime')}
            className={mark(k('runtime'))}
          >
            <select
              id={fid(k('runtime'))}
              className="lc-rf-select"
              value={live.runtime}
              disabled={!!locked('runtime')}
              onChange={(e) => editLive({ runtime: e.target.value as LiveConfig['runtime'] })}
            >
              {(Object.keys(RUNTIME_INFO) as LiveConfig['runtime'][]).map((runtime) => (
                <option key={runtime} value={runtime}>
                  {RUNTIME_INFO[runtime].label}
                </option>
              ))}
            </select>
          </Field>
          <Field
            label="Policy model"
            htmlFor={fid(k('policyModel'))}
            hint="Used when the policy asks an LLM"
            locked={locked('policyModel')}
            className={mark(k('policyModel'))}
          >
            <ModelSelect
              id={fid(k('policyModel'))}
              value={live.policyModel}
              models={models}
              sameAsLabel="None"
              disabled={!!locked('policyModel')}
              onChange={(v) => editLive({ policyModel: v })}
            />
          </Field>
          <Field
            label="Decision timeout (s)"
            htmlFor={fid(k('decisionTimeoutSeconds'))}
            locked={locked('decisionTimeoutSeconds')}
            className={mark(k('decisionTimeoutSeconds'))}
          >
            <NumberInput
              id={fid(k('decisionTimeoutSeconds'))}
              value={live.decisionTimeoutSeconds}
              min={L.decisionTimeoutSeconds.min}
              max={L.decisionTimeoutSeconds.max}
              disabled={!!locked('decisionTimeoutSeconds')}
              onChange={(v) => editLive({ decisionTimeoutSeconds: v })}
            />
          </Field>
          <Field
            label="Policy folder"
            htmlFor={fid(k('policyDir'))}
            hint="Inside the project folder, one sub-folder per version, e.g. rl/models"
            optional
            locked={locked('policyDir')}
            className={mark(k('policyDir'))}
          >
            <input
              id={fid(k('policyDir'))}
              className="lc-rf-input lc-rf-mono"
              value={live.policyDir ?? ''}
              placeholder=".localclaude/live/policies"
              spellCheck={false}
              autoComplete="off"
              disabled={!!locked('policyDir')}
              onChange={(e) => editLive({ policyDir: e.target.value || null })}
            />
          </Field>
          <Field
            label="Source tag"
            htmlFor={fid(k('sourceTagTemplate'))}
            hint="LOCALCLAUDE_SOURCE_TAG for the policy's actions; {version} is replaced"
            optional
            locked={locked('sourceTagTemplate')}
            className={mark(k('sourceTagTemplate'))}
          >
            <input
              id={fid(k('sourceTagTemplate'))}
              className="lc-rf-input lc-rf-mono"
              value={live.sourceTagTemplate ?? ''}
              placeholder="rl-v{version}"
              spellCheck={false}
              autoComplete="off"
              disabled={!!locked('sourceTagTemplate')}
              onChange={(e) => editLive({ sourceTagTemplate: e.target.value || null })}
            />
          </Field>
        </div>
      </FormSection>

      <FormSection id="s-learning" n="07" title="Learning" hint={`${learnTriggerText(live)}. A cycle needs at least 30 rewarded steps.`}>
        <div className="lc-rf-grid lc-rf-grid-2">
          <Field
            label="Learn every N observations"
            htmlFor={fid(k('learnEveryObservations'))}
            hint="Empty = off"
            locked={locked('learnEveryObservations')}
            className={mark(k('learnEveryObservations'))}
          >
            <OptionalNumberInput
              id={fid(k('learnEveryObservations'))}
              value={live.learnEveryObservations}
              min={L.learnEveryObservations.min}
              max={L.learnEveryObservations.max}
              placeholder="Off"
              disabled={!!locked('learnEveryObservations')}
              onChange={(v) => editLive({ learnEveryObservations: v })}
            />
          </Field>
          <Field
            label="Learn every M minutes"
            htmlFor={fid(k('learnEveryMinutes'))}
            hint="Empty = off"
            locked={locked('learnEveryMinutes')}
            className={mark(k('learnEveryMinutes'))}
          >
            <OptionalNumberInput
              id={fid(k('learnEveryMinutes'))}
              value={live.learnEveryMinutes}
              min={L.learnEveryMinutes.min}
              max={L.learnEveryMinutes.max}
              placeholder="Off"
              disabled={!!locked('learnEveryMinutes')}
              onChange={(v) => editLive({ learnEveryMinutes: v })}
            />
          </Field>
          <Field
            label="Evaluation window"
            htmlFor={fid(k('evaluationWindow'))}
            hint={`Holdout: the last ${holdout} observations`}
            locked={locked('evaluationWindow')}
            className={mark(k('evaluationWindow'))}
          >
            <NumberInput
              id={fid(k('evaluationWindow'))}
              value={live.evaluationWindow}
              min={L.evaluationWindow.min}
              max={L.evaluationWindow.max}
              disabled={!!locked('evaluationWindow')}
              onChange={(v) => editLive({ evaluationWindow: v })}
            />
          </Field>
          <Field
            label="Promote margin (%)"
            htmlFor={fid(k('promoteMarginPct'))}
            hint="How much a challenger must beat the champion"
            locked={locked('promoteMarginPct')}
            className={mark(k('promoteMarginPct'))}
          >
            <NumberInput
              id={fid(k('promoteMarginPct'))}
              integer={false}
              step={0.5}
              value={live.promoteMarginPct}
              min={L.promoteMarginPct.min}
              max={L.promoteMarginPct.max}
              disabled={!!locked('promoteMarginPct')}
              onChange={(v) => editLive({ promoteMarginPct: v })}
            />
          </Field>
          <Field
            label="Max policy versions"
            htmlFor={fid(k('maxPolicyVersions'))}
            hint="Empty = unlimited"
            locked={locked('maxPolicyVersions')}
            className={mark(k('maxPolicyVersions'))}
          >
            <OptionalNumberInput
              id={fid(k('maxPolicyVersions'))}
              value={live.maxPolicyVersions}
              min={L.maxPolicyVersions.min}
              max={L.maxPolicyVersions.max}
              placeholder="Unlimited"
              disabled={!!locked('maxPolicyVersions')}
              onChange={(v) => editLive({ maxPolicyVersions: v })}
            />
          </Field>
          <Field
            label="Shadow observations"
            htmlFor={fid(k('shadowObservations'))}
            hint="Live observations before a shadow decision"
            locked={locked('shadowObservations')}
            className={mark(k('shadowObservations'))}
          >
            <NumberInput
              id={fid(k('shadowObservations'))}
              value={live.shadowObservations}
              min={L.shadowObservations.min}
              max={L.shadowObservations.max}
              disabled={!!locked('shadowObservations') || !live.shadowChallenger}
              onChange={(v) => editLive({ shadowObservations: v })}
            />
          </Field>
        </div>
        <div className={clsx('lc-rf-toggle-row', mark(k('shadowChallenger')))}>
          <Toggle
            id={fid(k('shadowChallenger'))}
            checked={live.shadowChallenger}
            onChange={(v) => editLive({ shadowChallenger: v })}
            label="Shadow challenger"
            disabled={!!locked('shadowChallenger')}
          />
          <div>
            <span className="lc-rf-toggle-title">Shadow challenger</span>
            <p className="lc-rf-hint">Run a promising challenger next to the champion on live data before promoting it.</p>
          </div>
        </div>
      </FormSection>

      <FormSection id="s-models" n="08" title="Models & budget" hint="The builder writes policies and the reward function. The judge reflects and coordinates.">
        <ModelFields {...props} stepsLabel="Builder steps per cycle" />
      </FormSection>

      <FormSection id="s-safety" n="09" title="Safety & autonomy">
        <AutopilotField {...props} />
        <YoloField {...props} live />
        <Field label="Action mode" locked={locked('actionMode')} className={mark(k('actionMode'))}>
          <div className="lc-rf-kindtoggle is-wide" role="radiogroup" aria-label="Action mode">
            <button
              type="button"
              role="radio"
              aria-checked={live.actionMode === 'shadow'}
              className={clsx('lc-rf-kindtoggle-btn', live.actionMode === 'shadow' && 'is-on')}
              disabled={!!locked('actionMode')}
              onClick={() => editLive({ actionMode: 'shadow' })}
            >
              Shadow
            </button>
            <button
              type="button"
              role="radio"
              aria-checked={live.actionMode === 'live'}
              className={clsx('lc-rf-kindtoggle-btn is-danger', live.actionMode === 'live' && 'is-on')}
              disabled={!!locked('actionMode')}
              onClick={() => live.actionMode !== 'live' && setConfirmLive(true)}
            >
              Live
            </button>
          </div>
        </Field>
        {live.actionMode === 'live' ? (
          <div className="lc-rf-callout is-error" role="note">
            <TriangleAlert size={14} aria-hidden="true" />
            <span>
              Live actions: the policy may place orders, send messages or change systems. You are responsible for what it
              does. Challengers always run in shadow.
            </span>
          </div>
        ) : (
          <p className="lc-rf-hint">Shadow: actions are only logged and scored. The policy is told not to cause side effects.</p>
        )}
      </FormSection>

      <ConfirmModal
        open={confirmLive}
        title="Allow live actions?"
        message={
          <>
            With <strong>Live</strong> action mode the champion policy may place orders, send messages or change systems.
            You are responsible for what it does. The change is saved with SAVE.
          </>
        }
        confirmLabel="Allow live actions"
        danger
        onCancel={() => setConfirmLive(false)}
        onConfirm={() => {
          setConfirmLive(false);
          editLive({ actionMode: 'live' });
        }}
      />
    </>
  );
}
