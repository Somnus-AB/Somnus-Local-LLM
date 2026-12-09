import type { ReinforceRun } from '../../../../shared/protocol';
import type { ProjectRunPlan, ProjectRunResult } from '../../../../shared/reinforce';

/**
 * RUN ▶ (SPEC-PHASE3.md §20): when the button shows, when it is disabled and what its tooltip says, and how a
 * run-project result is presented. Pure helpers (tested in tests/web/reinforce-run-project.test.ts).
 */

/** What `POST /run-project` is doing / did for a run. */
export interface ProjectRunState {
  busy: boolean;
  result: ProjectRunResult | null;
  error: string | null;
}

export interface RunButtonState {
  visible: boolean;
  disabled: boolean;
  /** tooltip: the detected plan, or why the button is disabled */
  title: string;
}

export const RUN_BUTTON_BUSY_TITLE = 'The run is building and checking the project — it starts the app itself for its checks. Pause the run to run the project yourself.';
export const RUN_BUTTON_DEFAULT_TITLE = 'Run the project — it finds out how to start it';

/** A GOAL run whose engine is building / evaluating starts the app itself (the server refuses run-project then). */
export function engineOwnsApp(run: Pick<ReinforceRun, 'status' | 'phase' | 'config'>): boolean {
  return run.config.kind !== 'live' && run.status === 'running' && run.phase !== 'paused' && run.phase !== 'done';
}

export function runButtonState(run: Pick<ReinforceRun, 'status' | 'phase' | 'config'>, plan: ProjectRunPlan | null | undefined, busy: boolean): RunButtonState {
  const visible = !!run.config.workspace?.trim();
  if (engineOwnsApp(run)) return { visible, disabled: true, title: RUN_BUTTON_BUSY_TITLE };
  if (busy) return { visible, disabled: true, title: 'Starting the project…' };
  return { visible, disabled: false, title: plan?.summary ? `Run the project: ${plan.summary}` : RUN_BUTTON_DEFAULT_TITLE };
}

/** The plan to show: the one stored on the run (the server publishes every change), else one loaded with GET run-plan. */
export function currentPlan(run: Pick<ReinforceRun, 'runPlan'>, loaded: ProjectRunPlan | null | undefined): ProjectRunPlan | null {
  return run.runPlan ?? loaded ?? null;
}

/** http(s) URLs open in the browser; file URLs (static pages) are shown to copy. */
export function isWebUrl(url: string | null | undefined): url is string {
  return !!url && /^https?:\/\//i.test(url);
}

/** Headline of the result popover. */
export function resultHeadline(result: ProjectRunResult): string {
  if (!result.ok) return result.plan.run || result.output ? 'Did not run' : 'Nothing to run yet';
  if (result.plan.kind === 'static' && !result.processId) return 'Static page';
  if (result.processId) return result.url ? 'Running' : 'Started';
  return 'Finished';
}

export type ResultTone = 'success' | 'danger' | 'muted';

export function resultTone(result: ProjectRunResult): ResultTone {
  if (result.ok) return 'success';
  return result.plan.run || result.output ? 'danger' : 'muted';
}
