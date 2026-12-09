import '../../../styles/reinforce-live.css';
import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { clsx } from 'clsx';
import { ArrowLeft, LoaderCircle, RotateCw, ShieldAlert, ShieldCheck, TriangleAlert, Zap } from 'lucide-react';
import type { GlobalSettings, ModelInfo, ReinforceConfig, ReinforceRun, ReinforceStatus, UpdateReinforceRunRequest } from '../../../../shared/protocol';
import { api } from '../../../api/rest';
import { basename, errorMessage, samePath } from '../../../lib/format';
import { useLive } from '../../../state/liveStore';
import { useReinforce } from '../../../state/reinforceStore';
import { clampContextWindow, clampEffort, useApp } from '../../../state/store';
import { contextWindowChoices, effortLabel } from '../../conversation/composerLogic';
import { AUTOPILOT_EXPLANATION } from '../chat/autopilotLogic';
import { FolderField } from '../FolderField';
import { ModelFitNote } from '../formParts';
import { defaultBuilder, effortChoices } from '../reinforceLogic';
import { FeedSourceStep } from './FeedSourceStep';
import {
  Callout,
  DecimalInput,
  Hud,
  LiveConfirm,
  LiveField,
  LockBadge,
  LockedGroup,
  ModelPicker,
  RunStatusChip,
  Segmented,
  Switch,
} from './liveParts';
import {
  FEED_KIND_INFO,
  LIVE_DEFAULTS,
  LIVE_LIMITS,
  LIVE_WIZARD_STEPS,
  POLICY_KIND_INFO,
  REWARD_MODE_INFO,
  RUNTIME_INFO,
  buildCreateLiveRunRequest,
  buildLivePatch,
  configKey,
  defaultLiveDraft,
  deriveLiveTitle,
  describeFeed,
  draftFromConfig,
  isLiveConfig,
  issuesForStep,
  learnTriggerText,
  liveEditLocks,
  liveFieldId,
  patchAutonomy,
  patchLive,
  stepSummary,
  validateLiveDraft,
  validateLiveEdit,
  type LiveDraftInit,
  type LiveEditDraft,
  type LiveIssue,
  type LiveLocks,
  type LiveWizardDraft,
} from './liveLogic';
import { BaseFactsEditor } from './BaseFactsEditor';
import { BASE_LOCK_LABEL, baseLockOn } from './baseLogic';
import { DataSourcesEditor, HistoryEditor } from './DataSourcesEditor';
import { RulesEditor } from './RulesEditor';

export interface LiveWizardProps {
  /** Called with the created run — or, with `runId`, with the saved run */
  onCreated: (run: ReinforceRun) => void;
  onCancel: () => void;
  /**
   * Prefill. Without `runId`: a new run starts from this config (e.g. a coordinator draft). With `runId`: the form
   * starts from these values instead of the run's saved settings (only the differences are saved).
   */
  initialConfig?: ReinforceConfig;
  /** Edit an existing LIVE run (draft, paused or finished; HOT fields while running): saves via PATCH */
  runId?: string;
}

const LAST_STEP = LIVE_WIZARD_STEPS.length - 1;
const MAX_RECENT_WORKSPACES = 10;
const ALL_STEPS: ReadonlySet<number> = new Set(LIVE_WIZARD_STEPS.map((_, i) => i));

const OBJECTIVE_EXAMPLES = [
  'predict the next move of a price feed and only act when confident',
  'route incoming support tickets to the right team',
  'keep the API p95 latency under 200 ms by tuning cache and pool sizes',
  'decide when to water the plants from soil-moisture readings',
];

function draftInit(settings: GlobalSettings | null, models: ModelInfo[]): LiveDraftInit {
  // the builder must fit the GPU at its window; chosen automatically it gets ≥ 64K (reinforceLogic.defaultBuilder)
  const { builderModel, info, contextWindow } = defaultBuilder(settings, models, useApp.getState().gpuMemoryGb);
  return {
    // A live run commits to its folder on its own branch: the folder is always chosen consciously.
    workspace: '',
    builderModel,
    effort: clampEffort(settings?.defaultEffort ?? 'medium', info),
    contextWindow,
  };
}

/** Edit forms show the run's settings as saved: no default model is filled in for an unset one. */
function editInit(settings: GlobalSettings | null): LiveDraftInit {
  return {
    workspace: '',
    builderModel: '',
    effort: clampEffort(settings?.defaultEffort ?? 'medium', null),
    contextWindow: clampContextWindow(settings?.defaultContextWindow ?? 32768, null),
  };
}

/** Edit form of a run; `initialConfig` (if any) is laid over the run's saved settings. */
function seedEdit(run: ReinforceRun, initialConfig: ReinforceConfig | undefined, init: LiveDraftInit): LiveEditDraft {
  const acknowledged = run.config.live?.actionMode === 'live';
  const base = draftFromConfig(run.config, init, { title: run.title, acknowledged });
  let draft = base;
  if (initialConfig) {
    const merged: ReinforceConfig = {
      ...run.config,
      ...initialConfig,
      kind: 'live',
      workspace: initialConfig.workspace || run.config.workspace,
      live: run.config.live ? { ...run.config.live, ...(initialConfig.live ?? {}) } : (initialConfig.live ?? null),
    };
    draft = draftFromConfig(merged, init, {
      title: run.title,
      acknowledged: acknowledged && merged.live?.actionMode === 'live',
    });
  }
  return { draft, base, baseKey: configKey(run.config, run.title) };
}

function focusField(field: string): void {
  const el = document.getElementById(liveFieldId(field));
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

/** The folder as the server sees it (throws when it can't be opened). */
async function resolveFolder(path: string): Promise<string> {
  const cleaned = path.trim().replace(/^"(.*)"$/, '$1');
  const listing = await api.browse(cleaned);
  return listing.path || cleaned;
}

function lockNotice(status: ReinforceStatus | null): string | null {
  if (status === null || status === 'draft') return null;
  if (status === 'running') {
    return 'The run is running: changes apply at the next observation or improvement cycle. The data source, runtime, reward mode and delay, policy kind and action mode are locked until you pause it.';
  }
  return 'The workspace, data source and runtime are fixed once setup has run. Start a new run to change them.';
}

/**
 * LIVE run wizard (SPEC-PHASE3.md §9.1): objective → data (+ TEST FEED) → + / − rewards → policy → learning →
 * workspace, models & safety → START. New-run state lives in the live store so it survives navigating away; with
 * `runId` the same steps edit an existing run (settings panel of the run chat, §10.1) and save a PATCH.
 */
export default function LiveWizard({ onCreated, onCancel, initialConfig, runId }: LiveWizardProps) {
  useEffect(() => {
    useLive.getState().init();
  }, []);

  if (runId) {
    return <EditWizard key={runId} runId={runId} initialConfig={initialConfig} onCreated={onCreated} onCancel={onCancel} />;
  }
  return <CreateWizard initialConfig={initialConfig} onCreated={onCreated} onCancel={onCancel} />;
}

// ───────────────────────────── new run ─────────────────────────────

function CreateWizard({ initialConfig, onCreated, onCancel }: Omit<LiveWizardProps, 'runId'>) {
  const draft = useLive((s) => s.draft);
  const draftSeed = useLive((s) => s.draftSeed);
  const settings = useApp((s) => s.settings);
  const models = useApp((s) => s.models);
  const seedKey = useMemo(() => (initialConfig ? configKey(initialConfig) : null), [initialConfig]);

  useEffect(() => {
    const store = useLive.getState();
    if (initialConfig && seedKey !== null) {
      if (store.draftSeed !== seedKey || !store.draft) {
        store.setDraft(draftFromConfig(initialConfig, draftInit(settings, models)), seedKey);
      }
    } else if (!store.draft) {
      store.setDraft(defaultLiveDraft(draftInit(settings, models)), null);
    }
  }, [draft, draftSeed, seedKey, initialConfig, settings, models]);

  const update = useCallback((fn: (d: LiveWizardDraft) => LiveWizardDraft) => {
    const d = useLive.getState().draft;
    if (d) useLive.getState().setDraft(fn(d));
  }, []);

  // Fill in the builder model once the model list arrives.
  useEffect(() => {
    if (!draft || draft.builderModel || models.length === 0) return;
    const init = draftInit(settings, models);
    update((d) => (d.builderModel ? d : { ...d, builderModel: init.builderModel, effort: init.effort, contextWindow: init.contextWindow }));
  }, [draft, models, settings, update]);

  if (!draft || (seedKey !== null && draftSeed !== seedKey)) return null;
  return (
    <WizardBody
      draft={draft}
      update={update}
      edit={null}
      onCreated={onCreated}
      onCancel={onCancel}
      onReset={() =>
        useLive
          .getState()
          .setDraft(initialConfig ? draftFromConfig(initialConfig, draftInit(settings, models)) : defaultLiveDraft(draftInit(settings, models)))
      }
    />
  );
}

// ───────────────────────────── existing run ─────────────────────────────

interface EditContext {
  run: ReinforceRun;
  entry: LiveEditDraft;
  /** Re-seed the form from the saved run */
  onSaved: (run: ReinforceRun) => void;
}

function EditWizard({ runId, initialConfig, onCreated, onCancel }: Omit<LiveWizardProps, 'runId'> & { runId: string }) {
  const run = useReinforce((s) => s.runs[runId]);
  const runError = useReinforce((s) => s.runErrors[runId]);
  const edit = useLive((s) => s.editDrafts[runId]);
  const settings = useApp((s) => s.settings);
  const liveRun = run && isLiveConfig(run.config) ? run : null;

  useEffect(() => {
    if (!useReinforce.getState().runs[runId]) void useReinforce.getState().loadRun(runId);
  }, [runId]);

  useEffect(() => {
    if (!liveRun) return;
    const store = useLive.getState();
    const current = store.editDrafts[runId];
    if (!current) {
      store.setEditDraft(runId, seedEdit(liveRun, initialConfig, editInit(settings)));
      return;
    }
    // Settings changed elsewhere (chat, another window) and nothing is edited here: follow them silently.
    if (current.baseKey !== configKey(liveRun.config, liveRun.title)) {
      const pending = buildLivePatch(current.base, current.draft, liveEditLocks(liveRun.status));
      if (pending.changed.length === 0 && pending.refused.length === 0) {
        store.setEditDraft(runId, seedEdit(liveRun, undefined, editInit(settings)));
      }
    }
  }, [liveRun, runId, initialConfig, edit, settings]);

  const update = useCallback(
    (fn: (d: LiveWizardDraft) => LiveWizardDraft) => {
      const current = useLive.getState().editDrafts[runId];
      if (current) useLive.getState().setEditDraft(runId, { ...current, draft: fn(current.draft) });
    },
    [runId],
  );

  const reseed = useCallback(
    (saved?: ReinforceRun) => {
      const latest = useReinforce.getState().runs[runId] ?? saved ?? null;
      if (latest && isLiveConfig(latest.config)) useLive.getState().setEditDraft(runId, seedEdit(latest, undefined, editInit(useApp.getState().settings)));
    },
    [runId],
  );

  if (!run) {
    return (
      <div className="lc-rl lc-rl-wizard is-edit lc-rl-wiz-state">
        {runError ? (
          <Callout
            tone="error"
            title="Couldn't load the run"
            action={
              <button type="button" className="lc-btn lc-btn-mono lc-rl-btn-sm" onClick={() => void useReinforce.getState().loadRun(runId)}>
                <RotateCw size={12} aria-hidden="true" />
                Retry
              </button>
            }
          >
            {runError}
          </Callout>
        ) : (
          <div className="lc-rl-test-state" role="status">
            <LoaderCircle size={14} className="lc-spin" aria-hidden="true" />
            Loading the run settings…
          </div>
        )}
      </div>
    );
  }
  if (!liveRun) {
    return (
      <div className="lc-rl lc-rl-wizard is-edit lc-rl-wiz-state">
        <Callout tone="warning" title="Not a live run">
          This run has no live configuration, so the live settings can&apos;t be edited here.
        </Callout>
        <button type="button" className="lc-btn lc-btn-mono" onClick={onCancel}>
          Close
        </button>
      </div>
    );
  }
  if (!edit) return null;
  return (
    <WizardBody
      draft={edit.draft}
      update={update}
      edit={{ run: liveRun, entry: edit, onSaved: reseed }}
      onCreated={onCreated}
      onCancel={onCancel}
      onReset={() => reseed()}
    />
  );
}

// ───────────────────────────── shared body ─────────────────────────────

interface WizardBodyProps {
  draft: LiveWizardDraft;
  update: (fn: (d: LiveWizardDraft) => LiveWizardDraft) => void;
  /** null = creating a new run */
  edit: EditContext | null;
  onCreated: (run: ReinforceRun) => void;
  onCancel: () => void;
  /** New run: back to the defaults / prefill; existing run: discard the changes */
  onReset: () => void;
}

function WizardBody({ draft, update, edit, onCreated, onCancel, onReset }: WizardBodyProps) {
  const models = useApp((s) => s.models);
  const [shownSteps, setShownSteps] = useState<ReadonlySet<number>>(() => (edit ? ALL_STEPS : new Set()));
  const [submitting, setSubmitting] = useState<'start' | 'draft' | 'save' | null>(null);
  const [submitError, setSubmitError] = useState<string | null>(null);
  const [folderError, setFolderError] = useState<string | null>(null);
  const [confirmReset, setConfirmReset] = useState(false);
  const panelRef = useRef<HTMLElement>(null);

  const status = edit?.run.status ?? null;
  const base = edit?.entry.base ?? null;
  const locks = useMemo(() => liveEditLocks(status), [status]);
  const step = Math.min(LAST_STEP, Math.max(0, Math.floor(draft.step)));
  const validation = useMemo(
    () => (base ? validateLiveEdit(draft, base, models, locks) : { all: validateLiveDraft(draft, models), blocking: [] as LiveIssue[] }),
    [draft, base, models, locks],
  );
  const allIssues = validation.all;
  const patch = useMemo(() => (base ? buildLivePatch(base, draft, locks) : null), [base, draft, locks]);
  const changedCount = patch?.changed.length ?? 0;
  const stale = !!edit && edit.entry.baseKey !== configKey(edit.run.config, edit.run.title);

  const issueFor = useCallback(
    (field: string): string | null => {
      if (field === 'workspace' && folderError) return folderError;
      const issue = allIssues.find((i) => i.field === field);
      return issue && shownSteps.has(issue.step) ? issue.message : null;
    },
    [allIssues, shownSteps, folderError],
  );

  const goTo = (n: number) => {
    const target = Math.min(LAST_STEP, Math.max(0, n));
    update((d) => (d.step === target ? d : { ...d, step: target }));
    panelRef.current?.scrollIntoView({ block: 'start', behavior: 'smooth' });
  };

  const showIssue = (issues: readonly LiveIssue[]) => {
    setShownSteps((prev) => new Set([...prev, ...issues.map((i) => i.step)]));
    const first = issues[0];
    if (first.step !== step) goTo(first.step);
    window.setTimeout(() => focusField(first.field), 60);
  };

  const next = () => {
    const own = issuesForStep(allIssues, step);
    if (!edit && own.length > 0) {
      setShownSteps((prev) => new Set(prev).add(step));
      window.requestAnimationFrame(() => focusField(own[0].field));
      return;
    }
    goTo(step + 1);
  };

  const folderProblem = (err: unknown) => {
    setFolderError(`Can't open that folder: ${errorMessage(err)}`);
    setShownSteps((prev) => new Set(prev).add(LAST_STEP));
    goTo(LAST_STEP);
    window.setTimeout(() => focusField('workspace'), 60);
  };

  const create = async (start: boolean) => {
    if (submitting) return;
    setSubmitError(null);
    const issues = validateLiveDraft(draft, models);
    if (issues.length > 0) {
      setShownSteps(new Set(issues.map((i) => i.step)));
      showIssue(issues);
      return;
    }
    setSubmitting(start ? 'start' : 'draft');
    try {
      let workspace: string;
      try {
        workspace = await resolveFolder(draft.workspace);
      } catch (err) {
        folderProblem(err);
        return;
      }
      const run = await useLive.getState().createRun(buildCreateLiveRunRequest({ ...draft, workspace }, start));
      rememberWorkspace(workspace);
      useLive.getState().setDraft(null);
      onCreated(run);
    } catch (err) {
      setSubmitError(errorMessage(err));
    } finally {
      setSubmitting(null);
    }
  };

  const save = async (startAfter: boolean) => {
    if (submitting || !edit || !patch) return;
    setSubmitError(null);
    const issues = startAfter ? validation.all : validation.blocking;
    if (issues.length > 0) {
      showIssue(issues);
      return;
    }
    setSubmitting(startAfter ? 'start' : 'save');
    try {
      const req: UpdateReinforceRunRequest = {};
      if (patch.request.title !== undefined) req.title = patch.request.title;
      if (patch.request.config) req.config = { ...patch.request.config };
      if (req.config?.workspace !== undefined) {
        try {
          req.config.workspace = await resolveFolder(req.config.workspace);
        } catch (err) {
          folderProblem(err);
          return;
        }
      }
      let run = edit.run;
      if (req.title !== undefined || req.config !== undefined) {
        run = await useLive.getState().saveRun(run.id, req);
        if (req.config?.workspace) rememberWorkspace(req.config.workspace);
        edit.onSaved(run);
      }
      if (startAfter) {
        const started = await useReinforce.getState().runAction(run.id, 'start');
        if (!started) {
          setSubmitError(req.config || req.title ? 'The settings were saved, but the run did not start.' : 'The run did not start.');
          return;
        }
        run = useReinforce.getState().runs[run.id] ?? run;
      }
      onCreated(run);
    } catch (err) {
      setSubmitError(errorMessage(err));
    } finally {
      setSubmitting(null);
    }
  };

  const meta = LIVE_WIZARD_STEPS[step];
  const otherIssues = allIssues.filter((i) => shownSteps.has(i.step) && i.step !== step);
  const notice = lockNotice(status);

  return (
    <div className={clsx('lc-rl lc-rl-wizard', edit && 'is-edit')}>
      {edit ? (
        <header className="lc-rl-wiz-head is-edit">
          <div className="lc-rl-wiz-titles">
            <span className="lc-eyebrow">Live run · Settings</span>
            <h1 className="lc-rl-wiz-edit-title" title={edit.run.title}>
              {edit.run.title || 'Untitled live run'}
            </h1>
            <div className="lc-rl-row lc-rl-wrap">
              <RunStatusChip status={edit.run.status} />
              <Hud title={edit.run.config.workspace || undefined}>{edit.run.config.workspace ? basename(edit.run.config.workspace) : 'No folder yet'}</Hud>
            </div>
          </div>
          <div className="lc-rl-row">
            {changedCount > 0 && (
              <button type="button" className="lc-btn lc-btn-ghost lc-btn-mono" onClick={() => setConfirmReset(true)} disabled={!!submitting}>
                Discard changes
              </button>
            )}
            <button type="button" className="lc-btn lc-btn-mono" onClick={onCancel}>
              Close
            </button>
          </div>
        </header>
      ) : (
        <header className="lc-rl-wiz-head">
          <div className="lc-rl-wiz-titles">
            <span className="lc-eyebrow">Reinforce · New live run</span>
            <h1 className="lc-display lc-rl-wiz-title">
              Learn from live data. <strong>You define + and −.</strong>
            </h1>
          </div>
          <div className="lc-rl-row">
            <button type="button" className="lc-btn lc-btn-ghost lc-btn-mono" onClick={() => setConfirmReset(true)}>
              Reset
            </button>
            <button type="button" className="lc-btn lc-btn-mono" onClick={onCancel}>
              Cancel
            </button>
          </div>
        </header>
      )}

      {edit && (notice || (stale && changedCount > 0)) && (
        <div className="lc-rl-wiz-callouts">
          {stale && changedCount > 0 && (
            <Callout
              tone="warning"
              title="Changed elsewhere"
              action={
                <button type="button" className="lc-btn lc-btn-mono lc-rl-btn-sm" onClick={() => setConfirmReset(true)} disabled={!!submitting}>
                  <RotateCw size={12} aria-hidden="true" />
                  Reload
                </button>
              }
            >
              The run&apos;s settings changed since this form was opened (for example from the chat). Saving applies only
              your changes on top of the latest settings.
            </Callout>
          )}
          {notice && <Callout tone="info">{notice}</Callout>}
        </div>
      )}

      <div className="lc-rl-wiz-grid">
        <nav className="lc-rl-steps" aria-label="Wizard steps">
          <ol>
            {LIVE_WIZARD_STEPS.map((s, i) => {
              const stepIssues = issuesForStep(allIssues, i);
              const invalid = shownSteps.has(i) && stepIssues.length > 0;
              const done = i !== step && stepIssues.length === 0 && (!!edit || i < step || shownSteps.has(i));
              return (
                <li key={s.id}>
                  <button
                    type="button"
                    className={clsx('lc-rl-step', i === step && 'is-current', done && 'is-done', invalid && 'is-invalid')}
                    aria-current={i === step ? 'step' : undefined}
                    onClick={() => goTo(i)}
                  >
                    <span className="lc-rl-step-n">{s.n}</span>
                    <span className="lc-rl-step-text">
                      <span className="lc-rl-step-title">{s.title}</span>
                      <span className="lc-rl-step-sum">{stepSummary(draft, i)}</span>
                    </span>
                  </button>
                </li>
              );
            })}
          </ol>
          <div className="lc-rl-steps-foot">
            <Hud tone={draft.live.actionMode === 'live' ? 'danger' : undefined}>
              {draft.live.actionMode === 'live' ? 'Live actions' : 'Shadow mode'}
            </Hud>
            {draft.autopilot && (
              <Hud tone="success" title={`Autopilot — ${AUTOPILOT_EXPLANATION}`}>
                Autopilot
              </Hud>
            )}
            {draft.yolo && <Hud tone="warning">YOLO</Hud>}
          </div>
        </nav>

        <section ref={panelRef} className="lc-rl-panel" aria-labelledby="lc-rl-step-title">
          <header className="lc-rl-panel-head">
            <span className="lc-eyebrow">
              Step {meta.n} / {LIVE_WIZARD_STEPS[LAST_STEP].n}
            </span>
            <h2 id="lc-rl-step-title" className="lc-rl-panel-title">
              {meta.title}
            </h2>
            <p className="lc-rl-panel-hint">{meta.hint}</p>
          </header>

          <div className="lc-rl-panel-body">
            {step === 0 && <ObjectiveStep draft={draft} issueFor={issueFor} update={update} locks={locks} compact={!!edit} />}
            {step === 1 && (
              <>
                <FeedSourceStep draft={draft} issueFor={issueFor} update={update} locks={locks} />
                <ExtraDataSection draft={draft} issueFor={issueFor} update={update} locks={locks} />
              </>
            )}
            {step === 2 && (
              <RewardsStep
                draft={draft}
                issueFor={issueFor}
                update={update}
                locks={locks}
                declaredDelay={edit?.run.autopilotState?.declaredRewardDelay ?? null}
              />
            )}
            {step === 3 && <PolicyStep draft={draft} issueFor={issueFor} update={update} locks={locks} models={models} />}
            {step === 4 && <LearningStep draft={draft} issueFor={issueFor} update={update} locks={locks} />}
            {step === 5 && (
              <WorkspaceStep
                draft={draft}
                issueFor={issueFor}
                update={update}
                locks={locks}
                models={models}
                onFolderChange={() => setFolderError(null)}
                onEditStep={goTo}
              />
            )}
          </div>

          <footer className="lc-rl-panel-foot">
            {submitError && (
              <Callout tone="error" title={edit ? "Couldn't save the settings" : "Couldn't create the run"}>
                {submitError}
              </Callout>
            )}
            {patch && patch.refused.length > 0 && (
              <Callout tone="warning" title="Left out when you save">
                {patch.refused.join(', ')}:{' '}
                {status === 'running'
                  ? 'pause the run to change these (the workspace, data source and runtime need a new run).'
                  : 'fixed once setup has run — start a new run to change them.'}
              </Callout>
            )}
            {otherIssues.length > 0 && (
              <ul className="lc-rl-issues" aria-label={edit ? 'Fix these before starting' : 'Fix these first'}>
                {otherIssues.map((issue) => (
                  <li key={`${issue.field}:${issue.message}`}>
                    <button
                      type="button"
                      className="lc-rl-link"
                      onClick={() => {
                        goTo(issue.step);
                        window.setTimeout(() => focusField(issue.field), 60);
                      }}
                    >
                      {LIVE_WIZARD_STEPS[issue.step].n} · {issue.message}
                    </button>
                  </li>
                ))}
              </ul>
            )}
            <div className="lc-rl-nav">
              <button type="button" className="lc-btn lc-btn-mono" onClick={() => goTo(step - 1)} disabled={step === 0}>
                <ArrowLeft size={12} aria-hidden="true" />
                Back
              </button>
              {edit ? (
                <>
                  {step < LAST_STEP && (
                    <button type="button" className="lc-btn lc-btn-mono lc-arrow" onClick={next}>
                      Next
                    </button>
                  )}
                  <span className="lc-rl-nav-spacer" />
                  <span className={clsx('lc-rl-changes', changedCount > 0 && 'is-dirty')} title={patch?.changed.join(', ') || undefined}>
                    {changedCount === 0 ? 'No changes' : `${changedCount} ${changedCount === 1 ? 'change' : 'changes'}`}
                  </span>
                  {status === 'draft' && (
                    <button type="button" className="lc-btn lc-btn-mono lc-arrow" onClick={() => void save(true)} disabled={!!submitting}>
                      {submitting === 'start' && <LoaderCircle size={12} className="lc-spin" aria-hidden="true" />}
                      {changedCount > 0 ? 'Save & start' : 'Start'}
                    </button>
                  )}
                  <button
                    type="button"
                    className="lc-btn lc-btn-primary lc-btn-mono"
                    onClick={() => void save(false)}
                    disabled={!!submitting || changedCount === 0}
                  >
                    {submitting === 'save' && <LoaderCircle size={12} className="lc-spin" aria-hidden="true" />}
                    Save changes
                  </button>
                </>
              ) : (
                <>
                  <span className="lc-rl-nav-spacer" />
                  {step < LAST_STEP ? (
                    <button type="button" className="lc-btn lc-btn-primary lc-btn-mono lc-arrow" onClick={next}>
                      Next
                    </button>
                  ) : (
                    <>
                      <button type="button" className="lc-btn lc-btn-mono" onClick={() => void create(false)} disabled={!!submitting}>
                        {submitting === 'draft' && <LoaderCircle size={12} className="lc-spin" aria-hidden="true" />}
                        Save as draft
                      </button>
                      <button
                        type="button"
                        className="lc-btn lc-btn-primary lc-btn-mono lc-arrow"
                        onClick={() => void create(true)}
                        disabled={!!submitting}
                      >
                        {submitting === 'start' && <LoaderCircle size={12} className="lc-spin" aria-hidden="true" />}
                        Start
                      </button>
                    </>
                  )}
                </>
              )}
            </div>
          </footer>
        </section>
      </div>

      <LiveConfirm
        open={confirmReset}
        title={edit ? 'Discard your changes?' : 'Start over?'}
        confirmLabel={edit ? 'Discard' : 'Reset'}
        danger
        onCancel={() => setConfirmReset(false)}
        onConfirm={() => {
          setConfirmReset(false);
          setShownSteps(edit ? ALL_STEPS : new Set());
          setSubmitError(null);
          setFolderError(null);
          onReset();
        }}
      >
        {edit ? "The form goes back to the run's saved settings." : 'Every step of this wizard goes back to its defaults.'}
      </LiveConfirm>
    </div>
  );
}

interface StepProps {
  draft: LiveWizardDraft;
  issueFor: (field: string) => string | null;
  update: (fn: (d: LiveWizardDraft) => LiveWizardDraft) => void;
  locks: LiveLocks;
}

// ───────────────────────────── 01 objective ─────────────────────────────

function ObjectiveStep({ draft, issueFor, update, compact }: StepProps & { compact: boolean }) {
  const error = issueFor('objective');
  const live = draft.live;
  const facts = live.baseFacts ?? [];
  return (
    <div className="lc-rl-stack">
      <div className={clsx('lc-rl-objective', error && 'is-invalid')}>
        <label className="lc-rl-objective-prefix" htmlFor={liveFieldId('objective')}>
          Learn how to
        </label>
        <textarea
          id={liveFieldId('objective')}
          className="lc-rl-objective-input"
          rows={3}
          value={draft.live.objective}
          maxLength={LIVE_LIMITS.objectiveChars}
          placeholder="predict whether the next 1-minute candle closes higher, and only act when confident"
          aria-invalid={!!error || undefined}
          onChange={(e) => update((d) => patchLive(d, { objective: e.target.value }))}
        />
        <span className="lc-rl-objective-suffix" aria-hidden="true">
          … best.
        </span>
        {error && (
          <p className="lc-rl-error" role="alert">
            {error}
          </p>
        )}
      </div>

      {!compact && (
        <div className="lc-rl-examples">
          <span className="lc-rl-mini-label">Examples</span>
          <div className="lc-rl-chips">
            {OBJECTIVE_EXAMPLES.map((example) => (
              <button
                key={example}
                type="button"
                className="lc-rl-chip-btn"
                onClick={() => update((d) => patchLive(d, { objective: example }))}
              >
                {example}
              </button>
            ))}
          </div>
        </div>
      )}

      <LiveField
        label="Mission"
        optional
        htmlFor={liveFieldId('mission')}
        error={issueFor('mission')}
        hint="What the policy must always do — the run drafts it from your description at setup; edit it any time."
      >
        <textarea
          id={liveFieldId('mission')}
          className="lc-input"
          rows={3}
          maxLength={LIVE_LIMITS.missionChars}
          value={draft.live.mission ?? ''}
          placeholder="Drafted at setup from your description"
          aria-invalid={!!issueFor('mission') || undefined}
          onChange={(e) => update((d) => patchLive(d, { mission: e.target.value || null }))}
        />
      </LiveField>

      <div className="lc-rl-grid lc-rl-grid-2">
        <LiveField
          label="Round length (s)"
          optional
          htmlFor={liveFieldId('episodeSeconds')}
          error={issueFor('episodeSeconds')}
          hint="one round / episode of the market (e.g. 300 for a 5-minute market); empty = none"
        >
          <DecimalInput
            id={liveFieldId('episodeSeconds')}
            allowEmpty
            placeholder="None"
            value={live.episodeSeconds ?? null}
            min={LIVE_LIMITS.episodeSeconds.min}
            max={LIVE_LIMITS.episodeSeconds.max}
            invalid={!!issueFor('episodeSeconds')}
            onChange={(episodeSeconds) => update((d) => patchLive(d, { episodeSeconds }))}
          />
        </LiveField>
        <LiveField
          label="Max entries per round"
          optional
          htmlFor={liveFieldId('maxEntriesPerEpisode')}
          error={issueFor('maxEntriesPerEpisode')}
          hint="how many times the policy may open a position per round; the harness blocks orders above ~3× this per round length as a safety net"
        >
          <DecimalInput
            id={liveFieldId('maxEntriesPerEpisode')}
            integer
            allowEmpty
            placeholder="No limit"
            value={live.maxEntriesPerEpisode ?? null}
            min={LIVE_LIMITS.maxEntriesPerEpisode.min}
            max={LIVE_LIMITS.maxEntriesPerEpisode.max}
            invalid={!!issueFor('maxEntriesPerEpisode')}
            onChange={(maxEntriesPerEpisode) => update((d) => patchLive(d, { maxEntriesPerEpisode }))}
          />
        </LiveField>
      </div>

      {/* §19: the run looks the base facts up at setup — the list appears here once the run has a list (SETTINGS always shows it) */}
      {Array.isArray(live.baseFacts) && (
        <LiveField label="Base facts" hint="What the run looked up in the project docs and the data (✓ confirmed, ? unconfirmed). Rows you edit or add become yours.">
          <BaseFactsEditor facts={facts} onChange={(baseFacts) => update((d) => patchLive(d, { baseFacts }))} />
        </LiveField>
      )}

      <div className={clsx('lc-rl-card lc-rl-shadow-box', baseLockOn(live) && 'is-on')}>
        <div className="lc-rl-toggle-row">
          <Switch
            id={liveFieldId('baseLocked')}
            checked={baseLockOn(live)}
            label={BASE_LOCK_LABEL}
            onChange={(baseLocked) => update((d) => patchLive(d, { baseLocked }))}
          />
          <div>
            <span className="lc-rl-toggle-title">{BASE_LOCK_LABEL}</span>
            <p className="lc-rl-hint">
              The base is the mission, the round limits, the facts the run looks up in the docs and the data at setup, and
              the reward rules. While it is locked, changes the run wants are recorded as proposals you approve or reject on
              the dashboard — the run keeps working meanwhile.
            </p>
          </div>
        </div>
      </div>

      <LiveField label="Title" optional htmlFor={liveFieldId('title')}>
        <input
          id={liveFieldId('title')}
          className="lc-input"
          value={draft.title}
          maxLength={200}
          placeholder={deriveLiveTitle(draft.live.objective) || 'Taken from the objective'}
          onChange={(e) => update((d) => ({ ...d, title: e.target.value }))}
        />
      </LiveField>

      {!compact && (
        <ol className="lc-rl-explainer" aria-label="How a live run works">
          <li>
            <span className="lc-rl-explainer-n">01</span>
            <span className="lc-rl-explainer-title">Observe &amp; act</span>
            <span className="lc-rl-explainer-text">
              Every observation goes to the champion policy. Your + and − rules score each decision once its outcome is
              known.
            </span>
          </li>
          <li>
            <span className="lc-rl-explainer-n">02</span>
            <span className="lc-rl-explainer-title">Build a challenger</span>
            <span className="lc-rl-explainer-text">
              On schedule, the builder studies the best and worst steps and writes or trains a new policy version.
            </span>
          </li>
          <li>
            <span className="lc-rl-explainer-n">03</span>
            <span className="lc-rl-explainer-title">Prove it, then promote</span>
            <span className="lc-rl-explainer-text">
              Walk-forward replay on held-out data, optionally a shadow run next to the champion. Only a clear winner
              takes over.
            </span>
          </li>
        </ol>
      )}
    </div>
  );
}

// ───────────────────────────── 02b extra data & old data (§21) ─────────────────────────────

function ExtraDataSection({ draft, issueFor, update }: StepProps) {
  const live = draft.live;
  return (
    <div className="lc-rl-stack lc-rl-extra-data">
      <LiveField
        label="Data sources"
        optional
        error={issueFor('dataSources')}
        hint="Extra data polled on its own cadence and merged into every observation under context.<id> (+ context.<id>_at): key-less APIs from the catalogue (Binance, OKX, Coinbase, Fear & Greed, news rated by the judge model) or any http JSON / RSS URL. Editable while the run is running."
      >
        <DataSourcesEditor
          idPrefix={liveFieldId('dataSources')}
          sources={live.dataSources ?? []}
          onChange={(dataSources) => update((d) => patchLive(d, { dataSources: dataSources.length ? dataSources : null }))}
        />
      </LiveField>
      <LiveField
        label="Old data"
        optional
        error={issueFor('history')}
        hint="Folders or files of past rounds / bets. The run measures them for its starting point before the first policy is written, and again with its own rounds in every improvement cycle."
      >
        <HistoryEditor
          idPrefix={liveFieldId('history')}
          sources={live.history ?? []}
          onChange={(history) => update((d) => patchLive(d, { history: history.length ? history : null }))}
        />
      </LiveField>
    </div>
  );
}

// ───────────────────────────── 03 rewards ─────────────────────────────

function RewardsStep({ draft, issueFor, update, locks, declaredDelay }: StepProps & { declaredDelay: number | null }) {
  const live = draft.live;
  // §13.1.6: the reward module declares REWARD_DELAY_STEPS (settlement, fills) and the engine uses it.
  const delayAuto = live.rewardDelayAuto !== false;
  const declared = typeof declaredDelay === 'number' && Number.isFinite(declaredDelay) ? declaredDelay : null;
  return (
    <div className="lc-rl-stack">
      <p className="lc-rl-lead">
        Each rule becomes one term of the reward function: <strong>+</strong> rules add, <strong>−</strong> rules
        subtract, multiplied by their weight. Weight changes later apply immediately. You can leave the list empty:
        the run works the rules out from your objective and the project when it starts, and you can edit them then.
      </p>
      <RulesEditor rules={live.rewardRules} onChange={(rewardRules) => update((d) => patchLive(d, { rewardRules }))} issueFor={issueFor} />
      {issueFor('rules') && (
        <p className="lc-rl-error" role="alert" id={liveFieldId('rules')}>
          {issueFor('rules')}
        </p>
      )}
      <div className={clsx('lc-rl-card lc-rl-delay-box', delayAuto && 'is-on')}>
        <div className="lc-rl-toggle-row">
          <Switch
            id={liveFieldId('rewardDelayAuto')}
            checked={delayAuto}
            label="Reward delay from the reward module"
            onChange={(rewardDelayAuto) => update((d) => patchLive(d, { rewardDelayAuto }))}
          />
          <div>
            <span className="lc-rl-toggle-title">Reward delay from the reward module</span>
            <p className="lc-rl-hint">
              When an action&apos;s result is only known later (settlement, fills), the builder makes the reward module
              declare <code>REWARD_DELAY_STEPS</code> and score each step from later observations. The engine uses that
              delay instead of the manual one.
            </p>
            {delayAuto && (
              <p className="lc-rl-hint lc-rl-delay-declared" data-testid="declared-reward-delay">
                Declared by reward module:{' '}
                <strong>{declared === null ? 'not declared yet' : `${declared} ${declared === 1 ? 'step' : 'steps'}`}</strong>
                {declared === null ? ` · until then the manual delay (${live.rewardDelaySteps}) applies` : ''}
              </p>
            )}
          </div>
        </div>
      </div>
      <div className="lc-rl-grid lc-rl-grid-2">
        <LiveField
          label={delayAuto ? 'Manual reward delay (steps)' : 'Reward delay (steps)'}
          htmlFor={liveFieldId('rewardDelaySteps')}
          error={issueFor('rewardDelaySteps')}
          locked={locks.rewardDelaySteps}
          hint={
            delayAuto
              ? 'Fallback while the reward module has not declared a delay.'
              : 'The reward for step t is computed when observation t + delay arrives — e.g. 1 when a prediction is judged by the next price.'
          }
        >
          <DecimalInput
            id={liveFieldId('rewardDelaySteps')}
            integer
            value={live.rewardDelaySteps}
            min={LIVE_LIMITS.rewardDelaySteps.min}
            max={LIVE_LIMITS.rewardDelaySteps.max}
            invalid={!!issueFor('rewardDelaySteps')}
            onChange={(v) => v !== null && update((d) => patchLive(d, { rewardDelaySteps: v }))}
          />
        </LiveField>
        <LiveField label="Reward mode" hint={REWARD_MODE_INFO[live.rewardMode].description} locked={locks.rewardMode}>
          <Segmented
            value={live.rewardMode}
            ariaLabel="Reward mode"
            disabled={!!locks.rewardMode}
            options={(['code', 'judge', 'hybrid'] as const).map((m) => ({ value: m, label: REWARD_MODE_INFO[m].label }))}
            onChange={(rewardMode) => update((d) => patchLive(d, { rewardMode }))}
          />
        </LiveField>
      </div>
      <div className={clsx('lc-rl-card lc-rl-shadow-box', live.resetBudgetOnNewChampion !== false && 'is-on')}>
        <div className="lc-rl-toggle-row">
          <Switch
            id={liveFieldId('resetBudgetOnNewChampion')}
            checked={live.resetBudgetOnNewChampion !== false}
            label="Reset the paper budget when a new version takes over"
            onChange={(resetBudgetOnNewChampion) => update((d) => patchLive(d, { resetBudgetOnNewChampion }))}
          />
          <div>
            <span className="lc-rl-toggle-title">Reset the paper budget when a new version takes over</span>
            <p className="lc-rl-hint">
              Every policy version starts from the same bankroll, so versions are compared fairly. Uses the reset() of the
              environment interface; the dashboard can also reset it any time.
            </p>
          </div>
        </div>
        <LiveField
          label="Reset budget to ($)"
          optional
          htmlFor={liveFieldId('budgetCash')}
          error={issueFor('budgetCash')}
          hint="Empty = the environment's default."
          className="lc-rl-shadow-field"
        >
          <DecimalInput
            id={liveFieldId('budgetCash')}
            allowEmpty
            placeholder="Environment default"
            value={live.budgetCash ?? null}
            min={LIVE_LIMITS.budgetCash.min}
            max={LIVE_LIMITS.budgetCash.max}
            invalid={!!issueFor('budgetCash')}
            onChange={(budgetCash) => update((d) => patchLive(d, { budgetCash }))}
          />
        </LiveField>
      </div>
    </div>
  );
}

// ───────────────────────────── 04 policy ─────────────────────────────

function PolicyStep({ draft, issueFor, update, locks, models }: StepProps & { models: ModelInfo[] }) {
  const live = draft.live;
  return (
    <div className="lc-rl-stack">
      <LockedGroup locked={locks.policyKind}>
        <div className="lc-rl-options" role="radiogroup" aria-label="Policy kind">
          {(['auto', 'code', 'ml', 'llm'] as const).map((kind) => (
            <button
              key={kind}
              type="button"
              role="radio"
              aria-checked={live.policyKind === kind}
              className={clsx('lc-rl-option', live.policyKind === kind && 'is-on')}
              onClick={() => update((d) => patchLive(d, { policyKind: kind }))}
            >
              <span className="lc-rl-option-label">{POLICY_KIND_INFO[kind].label}</span>
              <span className="lc-rl-option-desc">{POLICY_KIND_INFO[kind].description}</span>
            </button>
          ))}
        </div>
      </LockedGroup>

      {(live.policyKind === 'llm' || live.policyKind === 'auto') && (
        <LiveField
          label={live.policyKind === 'llm' ? 'Policy model' : 'Policy model (if the builder picks an LLM policy)'}
          optional={live.policyKind === 'auto'}
          htmlFor={liveFieldId('policyModel')}
          error={issueFor('policyModel')}
          hint="Small, fast models keep decisions within the timeout."
        >
          <ModelPicker
            id={liveFieldId('policyModel')}
            value={live.policyModel}
            models={models}
            emptyLabel={live.policyKind === 'auto' ? 'Let the builder decide' : undefined}
            invalid={!!issueFor('policyModel')}
            onChange={(policyModel) => update((d) => patchLive(d, { policyModel }))}
          />
        </LiveField>
      )}

      <div className="lc-rl-grid lc-rl-grid-2">
        <LiveField label="Runtime" hint={RUNTIME_INFO[live.runtime].description} locked={locks.runtime}>
          <Segmented
            value={live.runtime}
            ariaLabel="Policy runtime"
            disabled={!!locks.runtime}
            options={(['python', 'node'] as const).map((r) => ({ value: r, label: RUNTIME_INFO[r].label }))}
            onChange={(runtime) => update((d) => patchLive(d, { runtime }))}
          />
        </LiveField>
        <LiveField
          label="Decision timeout (s)"
          htmlFor={liveFieldId('decisionTimeoutSeconds')}
          error={issueFor('decisionTimeoutSeconds')}
          hint="A slower decision becomes an error step and the runner restarts."
        >
          <DecimalInput
            id={liveFieldId('decisionTimeoutSeconds')}
            value={live.decisionTimeoutSeconds}
            min={LIVE_LIMITS.decisionTimeoutSeconds.min}
            max={LIVE_LIMITS.decisionTimeoutSeconds.max}
            invalid={!!issueFor('decisionTimeoutSeconds')}
            onChange={(v) => v !== null && update((d) => patchLive(d, { decisionTimeoutSeconds: v }))}
          />
        </LiveField>
      </div>
    </div>
  );
}

// ───────────────────────────── 05 learning ─────────────────────────────

function LearningStep({ draft, issueFor, update }: StepProps) {
  const live = draft.live;
  const L = LIVE_LIMITS;
  const holdout = Math.max(1, Math.round(live.evaluationWindow * 0.2));
  return (
    <div className="lc-rl-stack">
      <div className="lc-rl-grid lc-rl-grid-2">
        <div className="lc-rl-trigger">
          <div className="lc-rl-toggle-row">
            <Switch
              checked={live.learnEveryObservations !== null}
              label="Learn every N observations"
              onChange={(on) =>
                update((d) => patchLive(d, { learnEveryObservations: on ? LIVE_DEFAULTS.learnEveryObservations : null }))
              }
            />
            <span className="lc-rl-toggle-title">Every N observations</span>
          </div>
          <LiveField label="Observations" htmlFor={liveFieldId('learnEveryObservations')} error={issueFor('learnEveryObservations')}>
            <DecimalInput
              id={liveFieldId('learnEveryObservations')}
              integer
              value={live.learnEveryObservations}
              min={L.learnEveryObservations.min}
              max={L.learnEveryObservations.max}
              disabled={live.learnEveryObservations === null}
              placeholder="Off"
              invalid={!!issueFor('learnEveryObservations')}
              onChange={(v) => v !== null && update((d) => patchLive(d, { learnEveryObservations: v }))}
            />
          </LiveField>
        </div>
        <div className="lc-rl-trigger">
          <div className="lc-rl-toggle-row">
            <Switch
              checked={live.learnEveryMinutes !== null}
              label="Learn every M minutes"
              onChange={(on) => update((d) => patchLive(d, { learnEveryMinutes: on ? LIVE_DEFAULTS.learnEveryMinutes : null }))}
            />
            <span className="lc-rl-toggle-title">Every M minutes</span>
          </div>
          <LiveField label="Minutes" htmlFor={liveFieldId('learnEveryMinutes')} error={issueFor('learnEveryMinutes')}>
            <DecimalInput
              id={liveFieldId('learnEveryMinutes')}
              integer
              value={live.learnEveryMinutes}
              min={L.learnEveryMinutes.min}
              max={L.learnEveryMinutes.max}
              disabled={live.learnEveryMinutes === null}
              placeholder="Off"
              invalid={!!issueFor('learnEveryMinutes')}
              onChange={(v) => v !== null && update((d) => patchLive(d, { learnEveryMinutes: v }))}
            />
          </LiveField>
        </div>
      </div>
      <p className="lc-rl-hint">
        {learnTriggerText(live)}. A cycle needs at least 30 rewarded steps; LEARN NOW is always available on the
        dashboard.
      </p>

      <div className="lc-rl-grid lc-rl-grid-3">
        <LiveField
          label="Evaluation window"
          htmlFor={liveFieldId('evaluationWindow')}
          error={issueFor('evaluationWindow')}
          hint={`Last ${live.evaluationWindow} observations: the builder learns on the first 80 %, both policies are replayed on the last ${holdout}.`}
        >
          <DecimalInput
            id={liveFieldId('evaluationWindow')}
            integer
            value={live.evaluationWindow}
            min={L.evaluationWindow.min}
            max={L.evaluationWindow.max}
            invalid={!!issueFor('evaluationWindow')}
            onChange={(v) => v !== null && update((d) => patchLive(d, { evaluationWindow: v }))}
          />
        </LiveField>
        <LiveField
          label="Promote margin (%)"
          htmlFor={liveFieldId('promoteMarginPct')}
          error={issueFor('promoteMarginPct')}
          hint="How much a challenger's mean reward must beat the champion's."
        >
          <DecimalInput
            id={liveFieldId('promoteMarginPct')}
            value={live.promoteMarginPct}
            min={L.promoteMarginPct.min}
            max={L.promoteMarginPct.max}
            invalid={!!issueFor('promoteMarginPct')}
            onChange={(v) => v !== null && update((d) => patchLive(d, { promoteMarginPct: v }))}
          />
        </LiveField>
        <LiveField
          label="Max policy versions"
          htmlFor={liveFieldId('maxPolicyVersions')}
          error={issueFor('maxPolicyVersions')}
          hint="Empty = keep improving until you stop."
        >
          <DecimalInput
            id={liveFieldId('maxPolicyVersions')}
            integer
            allowEmpty
            placeholder="Unlimited"
            value={live.maxPolicyVersions}
            min={L.maxPolicyVersions.min}
            max={L.maxPolicyVersions.max}
            invalid={!!issueFor('maxPolicyVersions')}
            onChange={(v) => update((d) => patchLive(d, { maxPolicyVersions: v }))}
          />
        </LiveField>
      </div>

      <div className={clsx('lc-rl-card lc-rl-shadow-box', live.shadowChallenger && 'is-on')}>
        <div className="lc-rl-toggle-row">
          <Switch
            checked={live.shadowChallenger}
            label="Shadow challenger"
            onChange={(shadowChallenger) => update((d) => patchLive(d, { shadowChallenger }))}
          />
          <div>
            <span className="lc-rl-toggle-title">Shadow challenger</span>
            <p className="lc-rl-hint">
              A promising challenger decides on the same live observations next to the champion (without side effects)
              before it can be promoted. Shadow rewards are counterfactual — exact only when actions don&apos;t change
              future observations.
            </p>
          </div>
        </div>
        {live.shadowChallenger && (
          <LiveField
            label="Shadow observations"
            htmlFor={liveFieldId('shadowObservations')}
            error={issueFor('shadowObservations')}
            className="lc-rl-shadow-field"
          >
            <DecimalInput
              id={liveFieldId('shadowObservations')}
              integer
              value={live.shadowObservations}
              min={L.shadowObservations.min}
              max={L.shadowObservations.max}
              invalid={!!issueFor('shadowObservations')}
              onChange={(v) => v !== null && update((d) => patchLive(d, { shadowObservations: v }))}
            />
          </LiveField>
        )}
      </div>

      <div className="lc-rl-grid lc-rl-grid-2">
        <LiveField
          label="Time budget (min)"
          htmlFor={liveFieldId('maxMinutes')}
          error={issueFor('maxMinutes')}
          hint="Empty = runs until you stop it."
        >
          <DecimalInput
            id={liveFieldId('maxMinutes')}
            integer
            allowEmpty
            placeholder="No limit"
            value={draft.maxMinutes}
            min={L.maxMinutes.min}
            max={L.maxMinutes.max}
            invalid={!!issueFor('maxMinutes')}
            onChange={(v) => update((d) => ({ ...d, maxMinutes: v }))}
          />
        </LiveField>
        <LiveField
          label="Builder steps per cycle"
          htmlFor={liveFieldId('stepsPerIteration')}
          error={issueFor('stepsPerIteration')}
          hint="Model calls the builder may use for setup and each improvement cycle."
        >
          <DecimalInput
            id={liveFieldId('stepsPerIteration')}
            integer
            value={draft.stepsPerIteration}
            min={L.stepsPerIteration.min}
            max={L.stepsPerIteration.max}
            invalid={!!issueFor('stepsPerIteration')}
            onChange={(v) => v !== null && update((d) => ({ ...d, stepsPerIteration: v }))}
          />
        </LiveField>
      </div>
    </div>
  );
}

// ───────────────────────────── 06 workspace & models ─────────────────────────────

function WorkspaceStep({
  draft,
  issueFor,
  update,
  locks,
  models,
  onFolderChange,
  onEditStep,
}: StepProps & { models: ModelInfo[]; onFolderChange: () => void; onEditStep: (step: number) => void }) {
  const live = draft.live;
  const builderInfo = models.find((m) => m.name === draft.builderModel) ?? null;
  const efforts = effortChoices(builderInfo);
  const contextChoices = contextWindowChoices(builderInfo?.contextLength ?? null, draft.contextWindow);

  const review: { step: number; label: string; value: string }[] = [
    { step: 0, label: 'Objective', value: live.objective.trim() || '—' },
    { step: 1, label: 'Data', value: `${FEED_KIND_INFO[live.feed.kind].label} — ${describeFeed(live.feed)}` },
    { step: 2, label: 'Rewards', value: stepSummary(draft, 2) },
    { step: 3, label: 'Policy', value: stepSummary(draft, 3) },
    { step: 4, label: 'Learning', value: `${learnTriggerText(live)} · margin ${live.promoteMarginPct}% · ${live.shadowChallenger ? `shadow ${live.shadowObservations} obs` : 'no shadow run'}` },
    {
      step: 5,
      label: 'Autonomy',
      value: `${draft.autopilot ? 'Autopilot on' : 'Autopilot off'} · ${draft.yolo ? 'YOLO' : 'approvals'} · ${live.actionMode === 'live' ? 'live actions' : 'shadow'}`,
    },
  ];

  return (
    <div className="lc-rl-stack">
      <LiveField
        label="Workspace folder"
        htmlFor={liveFieldId('workspace')}
        error={issueFor('workspace')}
        locked={locks.workspace}
        hint="An existing program to improve, or an empty folder — the builder then writes the feed, reward and policy from scratch. The run works on its own git branch."
      >
        <FolderField
          id={liveFieldId('workspace')}
          value={draft.workspace}
          newFolderGoal={draft.live.objective}
          invalid={!!issueFor('workspace')}
          onChange={(path) => {
            onFolderChange();
            update((d) => ({ ...d, workspace: path }));
          }}
        />
      </LiveField>

      <div className="lc-rl-grid lc-rl-grid-4">
        <LiveField label="Builder model" htmlFor={liveFieldId('builderModel')} error={issueFor('builderModel')}>
          <ModelPicker
            id={liveFieldId('builderModel')}
            value={draft.builderModel || null}
            models={models}
            invalid={!!issueFor('builderModel')}
            onChange={(v) =>
              update((d) => {
                const info = models.find((m) => m.name === v) ?? null;
                return {
                  ...d,
                  builderModel: v ?? '',
                  effort: clampEffort(d.effort, info),
                  contextWindow: clampContextWindow(d.contextWindow, info),
                };
              })
            }
          />
        </LiveField>
        <LiveField label="Judge model" htmlFor={liveFieldId('judgeModel')} error={issueFor('judgeModel')}>
          <ModelPicker
            id={liveFieldId('judgeModel')}
            value={draft.judgeModel}
            models={models}
            emptyLabel="Same as builder"
            invalid={!!issueFor('judgeModel')}
            onChange={(judgeModel) => update((d) => ({ ...d, judgeModel }))}
          />
        </LiveField>
        <LiveField label="Effort" htmlFor={liveFieldId('effort')}>
          <select
            id={liveFieldId('effort')}
            className="lc-input lc-rl-select"
            value={draft.effort}
            onChange={(e) => update((d) => ({ ...d, effort: e.target.value as LiveWizardDraft['effort'] }))}
          >
            {efforts.map((effort) => (
              <option key={effort} value={effort}>
                {effortLabel(effort)}
              </option>
            ))}
          </select>
        </LiveField>
        <LiveField label="Context window" htmlFor={liveFieldId('contextWindow')}>
          <select
            id={liveFieldId('contextWindow')}
            className="lc-input lc-rl-select"
            value={draft.contextWindow}
            onChange={(e) => update((d) => ({ ...d, contextWindow: Number(e.target.value) }))}
          >
            {contextChoices.map((c) => (
              <option key={c.value} value={c.value} disabled={c.disabled}>
                {c.label} tokens
              </option>
            ))}
          </select>
        </LiveField>
      </div>
      <ModelFitNote model={builderInfo} contextWindow={draft.contextWindow} />
      {builderInfo && !builderInfo.capabilities.tools && (
        <Callout tone="warning">
          {builderInfo.name} has no native tool calling, so the builder will be less reliable. Prefer a model from the
          “Native tool calling” group.
        </Callout>
      )}

      <div className={clsx('lc-rl-card lc-rl-autopilot', draft.autopilot ? 'is-on' : 'is-off')} data-testid="autopilot-field">
        <div className="lc-rl-toggle-row">
          <Switch
            id={liveFieldId('autopilot')}
            checked={draft.autopilot}
            label="Autopilot"
            onChange={(autopilot) => update((d) => patchAutonomy(d, { autopilot }))}
          />
          <div>
            <span className="lc-rl-toggle-title">
              <Zap size={11} aria-hidden="true" /> Autopilot
            </span>
            {draft.autopilot ? (
              <p className="lc-rl-autopilot-text">
                <strong>Runs alone</strong> — {AUTOPILOT_EXPLANATION}. Failed setup and improvement cycles are retried
                with backoff and a fallback builder model, a stalled feed or crashed environment is repaired, questions
                from the builder are answered automatically. It keeps YOLO on and never flips shadow to live by itself.
              </p>
            ) : (
              <p className="lc-rl-hint">
                Off: a failed cycle pauses the run, the builder waits for your answers and nothing resumes after a
                restart. Turning it on also turns YOLO on.
              </p>
            )}
          </div>
        </div>
      </div>

      <div className={clsx('lc-rl-card lc-rl-yolo', draft.yolo ? 'is-on' : 'is-off')}>
        <div className="lc-rl-toggle-row">
          <Switch checked={draft.yolo} label="YOLO mode" danger onChange={(yolo) => update((d) => patchAutonomy(d, { yolo }))} />
          <div>
            <span className="lc-rl-toggle-title">YOLO mode</span>
            {draft.yolo ? (
              <p className="lc-rl-yolo-text is-warning">
                <ShieldAlert size={14} aria-hidden="true" />
                <span>
                  <strong>Builder sessions auto-approve every command and file change in this folder</strong>, and the
                  generated reward function is used without your review. YOLO never enables live actions.
                </span>
              </p>
            ) : (
              <p className="lc-rl-yolo-text">
                <ShieldCheck size={14} aria-hidden="true" />
                <span>
                  File edits in the folder are auto-approved; commands wait for your approval on the dashboard. You review
                  and approve the reward function before the policy acts.
                </span>
              </p>
            )}
          </div>
        </div>
      </div>

      <div className={clsx('lc-rl-card lc-rl-action-mode', live.actionMode === 'live' && 'is-live')}>
        <div className="lc-rl-action-head">
          <div>
            <span className="lc-rl-toggle-title">
              Action mode
              {locks.actionMode && <LockBadge />}
            </span>
            <p className="lc-rl-hint">
              {locks.actionMode
                ? locks.actionMode
                : live.actionMode === 'shadow'
                  ? 'Shadow: actions are only logged and scored. The policy is told not to cause side effects.'
                  : 'Live: the champion policy may act for real. Challengers always run in shadow.'}
            </p>
          </div>
          <Segmented
            value={live.actionMode}
            ariaLabel="Action mode"
            disabled={!!locks.actionMode}
            options={[
              { value: 'shadow', label: 'Shadow' },
              { value: 'live', label: 'Live', tone: 'danger' },
            ]}
            onChange={(actionMode) => update((d) => patchLive(d, { actionMode }))}
          />
        </div>
        {live.actionMode === 'live' && (
          <div className="lc-rl-live-warning">
            <p>
              <TriangleAlert size={15} aria-hidden="true" />
              <span>
                <strong>The policy may place orders, send messages or change systems — you are responsible for what it
                does.</strong>{' '}
                Start in shadow until the reward and the policy behave the way you expect.
              </span>
            </p>
            {!locks.actionMode && (
              <label className={clsx('lc-rl-check', issueFor('liveAcknowledged') && 'is-invalid')}>
                <input
                  id={liveFieldId('liveAcknowledged')}
                  type="checkbox"
                  checked={draft.liveAcknowledged}
                  onChange={(e) => update((d) => ({ ...d, liveAcknowledged: e.target.checked }))}
                />
                <span>I understand the risk and accept responsibility for the policy&apos;s live actions.</span>
              </label>
            )}
            {!locks.actionMode && issueFor('liveAcknowledged') && (
              <p className="lc-rl-error" role="alert">
                {issueFor('liveAcknowledged')}
              </p>
            )}
          </div>
        )}
      </div>

      <section className="lc-rl-review" aria-label="Review">
        <span className="lc-eyebrow">Review</span>
        <dl>
          {review.map((r) => (
            <div key={r.label} className="lc-rl-review-row">
              <dt>{r.label}</dt>
              <dd title={r.value}>{r.value}</dd>
              {r.step !== LAST_STEP ? (
                <button type="button" className="lc-rl-link" onClick={() => onEditStep(r.step)}>
                  Edit
                </button>
              ) : (
                <span className="lc-rl-mono-faint">this step</span>
              )}
            </div>
          ))}
        </dl>
      </section>
    </div>
  );
}
