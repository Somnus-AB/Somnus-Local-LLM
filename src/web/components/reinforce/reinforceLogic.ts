/**
 * Pure helpers for the Reinforce UI (SPEC-PHASE3.md §4.3): config defaults & validation, pipeline and chart
 * geometry, formatting, run summaries and child-session event application. No React / DOM dependencies.
 */
import type {
  AssistantMessage,
  ChatMessage,
  Effort,
  GlobalSettings,
  ModelInfo,
  ReinforceCheck,
  ReinforceConfig,
  ReinforceIteration,
  ReinforcePhase,
  ReinforceRun,
  ReinforceRunSummary,
  ReinforceStatus,
  ReinforceSuggestion,
  ServerEvent,
  Session,
} from '../../../shared/protocol';
import type { ReinforceKind } from '../../../shared/reinforce';
import { PREFERRED_BUILDER_CONTEXT_WINDOW, preferredBuilderContextWindow } from '../../../shared/modelFit';
import { clampContextWindow, clampEffort, isAutoPickedModel, pickDefaultModel } from '../../state/store';
import { randomId } from '../../lib/ids';
import { isSelectableModel } from '../conversation/composerLogic';

// ───────────────────────────── defaults & limits ─────────────────────────────

export const REINFORCE_DEFAULTS = {
  maxIterations: 8,
  maxMinutes: null as number | null,
  targetScore: 90,
  patience: 3,
  stepsPerIteration: 40,
  yolo: true,
  keepBest: true,
  /** §13: new runs run alone (retries, self-heals, resumes after restarts; implies YOLO) */
  autopilot: true,
} as const;

export const REINFORCE_LIMITS = {
  maxIterations: { min: 1, max: 100 },
  maxMinutes: { min: 1, max: 24 * 60 },
  targetScore: { min: 1, max: 100 },
  patience: { min: 1, max: 20 },
  stepsPerIteration: { min: 1, max: 500 },
  weight: { min: 0.1, max: 100 },
  expectStatus: { min: 100, max: 599 },
} as const;

export const CHECK_KINDS: readonly ReinforceCheck['kind'][] = ['command', 'http', 'browser', 'judge'];

export const APP_URL_PLACEHOLDER = '{appUrl}';

const CHECK_DEFAULTS: Record<ReinforceCheck['kind'], Omit<ReinforceCheck, 'id' | 'kind'>> = {
  command: { label: 'Command succeeds', weight: 1, command: '' },
  http: { label: 'App responds', weight: 1, url: APP_URL_PLACEHOLDER, expectStatus: 200 },
  browser: {
    label: 'Looks right in the browser',
    weight: 1,
    url: APP_URL_PLACEHOLDER,
    rubric: 'The page renders without console errors, is usable, and visibly matches the goal.',
  },
  judge: {
    label: 'Meets the goal',
    weight: 2,
    rubric: 'Implements the goal completely and correctly, with clean, working code.',
  },
};

export function checkKindLabel(kind: ReinforceCheck['kind']): string {
  switch (kind) {
    case 'command':
      return 'Command';
    case 'http':
      return 'HTTP';
    case 'browser':
      return 'Browser';
    case 'judge':
      return 'Judge';
    default:
      return String(kind);
  }
}

export function newCheckId(): string {
  return randomId('chk', 8);
}

export function createCheck(kind: ReinforceCheck['kind']): ReinforceCheck {
  return { id: newCheckId(), kind, ...CHECK_DEFAULTS[kind] };
}

function clampNumber(value: unknown, min: number, max: number, fallback: number): number {
  const n = typeof value === 'number' ? value : typeof value === 'string' && value.trim() ? Number(value) : NaN;
  if (!Number.isFinite(n)) return fallback;
  return Math.min(max, Math.max(min, n));
}

function clampInt(value: unknown, min: number, max: number, fallback: number): number {
  return Math.round(clampNumber(value, min, max, fallback));
}

function trimOrNull(value: string | null | undefined): string | null {
  const v = (value ?? '').trim();
  return v ? v : null;
}

/** Keeps only the fields that matter for the check's kind, trimmed; weight clamped (default 1). */
export function sanitizeCheck(check: ReinforceCheck): ReinforceCheck {
  const kind: ReinforceCheck['kind'] = CHECK_KINDS.includes(check.kind) ? check.kind : 'judge';
  const out: ReinforceCheck = {
    id: check.id && check.id.trim() ? check.id.trim() : newCheckId(),
    kind,
    label: (check.label ?? '').trim(),
    weight: Math.round(clampNumber(check.weight, REINFORCE_LIMITS.weight.min, REINFORCE_LIMITS.weight.max, 1) * 10) / 10,
  };
  if (kind === 'command') out.command = (check.command ?? '').trim();
  if (kind === 'http' || kind === 'browser') out.url = (check.url ?? '').trim();
  if (kind === 'http') {
    out.expectStatus = clampInt(check.expectStatus, REINFORCE_LIMITS.expectStatus.min, REINFORCE_LIMITS.expectStatus.max, 200);
  }
  if (kind === 'browser' || kind === 'judge') out.rubric = (check.rubric ?? '').trim();
  return out;
}

/** Changes a check's kind, carrying over the label when the user customized it. */
export function changeCheckKind(check: ReinforceCheck, kind: ReinforceCheck['kind']): ReinforceCheck {
  if (check.kind === kind) return check;
  const fresh = { ...CHECK_DEFAULTS[kind] };
  const customizedLabel = check.label.trim() && check.label !== CHECK_DEFAULTS[check.kind].label;
  return {
    id: check.id,
    kind,
    ...fresh,
    label: customizedLabel ? check.label : fresh.label,
    weight: check.weight,
    ...(kind === 'http' || kind === 'browser' ? { url: check.url?.trim() ? check.url : fresh.url } : {}),
    ...((kind === 'browser' || kind === 'judge') && check.rubric?.trim() ? { rubric: check.rubric } : {}),
  };
}

/** Model groups for the builder/judge selects: tool-capable models first. */
export function modelGroups(models: ModelInfo[]): { tools: ModelInfo[]; other: ModelInfo[] } {
  const selectable = models.filter(isSelectableModel);
  return {
    tools: selectable.filter((m) => m.capabilities.tools),
    other: selectable.filter((m) => !m.capabilities.tools),
  };
}

/** Effort levels to offer for a model (all when unknown). */
export function effortChoices(model: ModelInfo | null | undefined): Effort[] {
  if (!model) return ['off', 'low', 'medium', 'high'];
  return model.supportedEfforts.length > 0 ? [...model.supportedEfforts] : ['off'];
}

/**
 * Builder model + context window for a new run when the user did not configure a default code model: the model
 * must fit the GPU at the window it will run with, and an automatically chosen builder gets at least a 64K window
 * (32K compacts too often when it reads big docs). A configured default keeps the user's window.
 */
export function defaultBuilder(
  settings: GlobalSettings | null,
  models: ModelInfo[],
  gpuMemoryGb: number | null,
): { builderModel: string; info: ModelInfo | null; contextWindow: number } {
  const base = settings?.defaultContextWindow ?? 32768;
  const auto = isAutoPickedModel('code', settings, models);
  const builderModel = pickDefaultModel('code', settings, models, gpuMemoryGb, auto ? Math.max(base, PREFERRED_BUILDER_CONTEXT_WINDOW) : base);
  const info = models.find((m) => m.name === builderModel) ?? null;
  const contextWindow = auto && info ? preferredBuilderContextWindow(info, base) : clampContextWindow(base, info);
  return { builderModel, info, contextWindow };
}

export function defaultReinforceConfig(settings: GlobalSettings | null, models: ModelInfo[], gpuMemoryGb: number | null = null): ReinforceConfig {
  const { builderModel, info, contextWindow } = defaultBuilder(settings, models, gpuMemoryGb);
  return {
    kind: 'goal',
    goal: '',
    workspace: settings?.recentWorkspaces?.[0] ?? '',
    successCriteria: '',
    checks: [createCheck('judge')],
    appStartCommand: null,
    appUrl: null,
    appReadyPattern: null,
    builderModel,
    judgeModel: null,
    effort: clampEffort(settings?.defaultEffort ?? 'medium', info),
    contextWindow,
    maxIterations: REINFORCE_DEFAULTS.maxIterations,
    maxMinutes: REINFORCE_DEFAULTS.maxMinutes,
    targetScore: REINFORCE_DEFAULTS.targetScore,
    patience: REINFORCE_DEFAULTS.patience,
    stepsPerIteration: REINFORCE_DEFAULTS.stepsPerIteration,
    yolo: REINFORCE_DEFAULTS.yolo,
    keepBest: REINFORCE_DEFAULTS.keepBest,
    autopilot: REINFORCE_DEFAULTS.autopilot,
  };
}

/** Applies a patch; a builder model change re-clamps effort and context window to what that model supports. */
export function patchConfig(config: ReinforceConfig, patch: Partial<ReinforceConfig>, models: ModelInfo[]): ReinforceConfig {
  const next: ReinforceConfig = { ...config, ...patch };
  const modelChanged = patch.builderModel !== undefined && patch.builderModel !== config.builderModel;
  if (modelChanged || patch.effort !== undefined || patch.contextWindow !== undefined) {
    const info = models.find((m) => m.name === next.builderModel) ?? null;
    if (info) {
      next.effort = clampEffort(next.effort, info);
      next.contextWindow = clampContextWindow(next.contextWindow, info);
    }
  }
  return next;
}

/** Trimmed strings, empty app fields → null, sanitized checks, numbers clamped to sane ranges. */
export function normalizeConfig(config: ReinforceConfig): ReinforceConfig {
  const L = REINFORCE_LIMITS;
  const minutes = config.maxMinutes === null ? null : clampInt(config.maxMinutes, L.maxMinutes.min, L.maxMinutes.max, 60);
  return {
    kind: config.kind ?? 'goal',
    ...(config.live !== undefined ? { live: config.live } : {}),
    goal: config.goal.trim(),
    workspace: config.workspace.trim().replace(/^"(.*)"$/, '$1'),
    successCriteria: config.successCriteria.trim(),
    checks: config.checks.map(sanitizeCheck),
    appStartCommand: trimOrNull(config.appStartCommand),
    appUrl: trimOrNull(config.appUrl),
    appReadyPattern: trimOrNull(config.appReadyPattern),
    builderModel: config.builderModel.trim(),
    judgeModel: trimOrNull(config.judgeModel),
    effort: config.effort,
    contextWindow: clampInt(config.contextWindow, 1024, 1 << 21, 32768),
    maxIterations: clampInt(config.maxIterations, L.maxIterations.min, L.maxIterations.max, REINFORCE_DEFAULTS.maxIterations),
    maxMinutes: minutes,
    targetScore: clampNumber(config.targetScore, L.targetScore.min, L.targetScore.max, REINFORCE_DEFAULTS.targetScore),
    patience: clampInt(config.patience, L.patience.min, L.patience.max, REINFORCE_DEFAULTS.patience),
    stepsPerIteration: clampInt(
      config.stepsPerIteration,
      L.stepsPerIteration.min,
      L.stepsPerIteration.max,
      REINFORCE_DEFAULTS.stepsPerIteration,
    ),
    yolo: config.yolo,
    keepBest: config.keepBest,
    // Autopilot needs YOLO (§13.1); a config without the field stays without it (autopilot off).
    ...(config.autopilot !== undefined ? { autopilot: config.autopilot === true && config.yolo } : {}),
    ...(config.libraryIds !== undefined ? { libraryIds: [...new Set(config.libraryIds)].slice(0, 10) } : {}),
  };
}

export interface ConfigIssue {
  /** 'goal' | 'workspace' | 'builderModel' | 'checks' | 'appUrl' | `check:<id>` | numeric field names */
  field: string;
  message: string;
}

function isHttpUrl(value: string): boolean {
  try {
    const u = new URL(value);
    return u.protocol === 'http:' || u.protocol === 'https:';
  } catch {
    return false;
  }
}

/** Validates a (normalized) config. An empty list means it can be started. */
export function validateConfig(config: ReinforceConfig, models: ModelInfo[] = []): ConfigIssue[] {
  const issues: ConfigIssue[] = [];
  if (!config.goal.trim()) issues.push({ field: 'goal', message: 'Describe the goal.' });
  if (!config.workspace.trim()) issues.push({ field: 'workspace', message: 'Choose a project folder.' });
  if (!config.builderModel.trim()) {
    issues.push({ field: 'builderModel', message: 'Choose a builder model.' });
  } else if (models.length > 0 && !models.some((m) => m.name === config.builderModel)) {
    issues.push({ field: 'builderModel', message: `${config.builderModel} isn't installed in Ollama.` });
  }
  if (config.judgeModel && models.length > 0 && !models.some((m) => m.name === config.judgeModel)) {
    issues.push({ field: 'judgeModel', message: `${config.judgeModel} isn't installed in Ollama.` });
  }
  if (config.appUrl && !isHttpUrl(config.appUrl)) {
    issues.push({ field: 'appUrl', message: 'The app URL must start with http:// or https://.' });
  }
  if (config.checks.length === 0) issues.push({ field: 'checks', message: 'Add at least one check to score against.' });
  const seen = new Set<string>();
  for (const [i, check] of config.checks.entries()) {
    const name = check.label.trim() || `Check ${i + 1}`;
    const field = `check:${check.id}`;
    if (seen.has(check.id)) issues.push({ field, message: `${name}: duplicate check id.` });
    seen.add(check.id);
    if (!check.label.trim()) issues.push({ field, message: `Check ${i + 1}: give it a label.` });
    if (!(check.weight > 0)) issues.push({ field, message: `${name}: the weight must be greater than 0.` });
    if (check.kind === 'command' && !check.command?.trim()) {
      issues.push({ field, message: `${name}: enter the command to run (passes on exit code 0).` });
    }
    if (check.kind === 'http' || check.kind === 'browser') {
      const url = check.url?.trim() ?? '';
      if (!url) {
        issues.push({ field, message: `${name}: enter a URL.` });
      } else if (url.includes(APP_URL_PLACEHOLDER)) {
        if (!config.appUrl) issues.push({ field, message: `${name}: uses ${APP_URL_PLACEHOLDER} but no app URL is set.` });
      } else if (!isHttpUrl(url) && !/^file:\/\//i.test(url)) {
        issues.push({ field, message: `${name}: the URL must start with http://, https:// or file://.` });
      }
    }
    if (check.kind === 'browser' && !check.rubric?.trim()) {
      issues.push({ field, message: `${name}: describe what to look for (rubric).` });
    }
  }
  if (config.maxMinutes !== null && !(config.maxMinutes > 0)) {
    issues.push({ field: 'maxMinutes', message: 'The time budget must be at least 1 minute.' });
  }
  return issues;
}

/** Suggestion from POST /api/reinforce/suggest applied to a config: checks replaced, empty app fields filled. */
export function mergeSuggestion(config: ReinforceConfig, suggestion: ReinforceSuggestion): ReinforceConfig {
  const used = new Set<string>();
  const checks = (Array.isArray(suggestion.checks) ? suggestion.checks : []).map((c) => {
    const sane = sanitizeCheck({ ...c, weight: c.weight ?? 1 } as ReinforceCheck);
    if (used.has(sane.id)) sane.id = newCheckId();
    used.add(sane.id);
    return sane;
  });
  return {
    ...config,
    checks: checks.length > 0 ? checks : config.checks,
    appStartCommand: config.appStartCommand?.trim() ? config.appStartCommand : (suggestion.appStartCommand ?? null),
    appUrl: config.appUrl?.trim() ? config.appUrl : (suggestion.appUrl ?? null),
    appReadyPattern: config.appReadyPattern?.trim() ? config.appReadyPattern : (suggestion.appReadyPattern ?? null),
    successCriteria: config.successCriteria.trim() ? config.successCriteria : (suggestion.successCriteria ?? ''),
  };
}

/** Copy of a run's config for "Run again": fresh check ids so the new run is independent. */
export function cloneConfigForRerun(config: ReinforceConfig): ReinforceConfig {
  return { ...config, checks: config.checks.map((c) => ({ ...c, id: newCheckId() })) };
}

/** First line of the goal, at most `max` characters. */
export function deriveTitle(goal: string, max = 60): string {
  const line = goal.trim().split(/\r?\n/)[0]?.trim() ?? '';
  if (line.length <= max) return line;
  return `${line.slice(0, max - 1).trimEnd()}…`;
}

// ───────────────────────────── formatting ─────────────────────────────

export function formatScore(score: number | null | undefined): string {
  if (score === null || score === undefined || !Number.isFinite(score)) return '—';
  const rounded = Math.round(score * 10) / 10;
  return Number.isInteger(rounded) ? String(rounded) : rounded.toFixed(1);
}

/** "+3.2", "−1.5" (true minus sign), "±0"; '' for null. */
export function formatDelta(delta: number | null | undefined): string {
  if (delta === null || delta === undefined || !Number.isFinite(delta)) return '';
  const rounded = Math.round(delta * 10) / 10;
  if (rounded === 0) return '±0';
  const abs = Math.abs(rounded);
  const text = Number.isInteger(abs) ? String(abs) : abs.toFixed(1);
  return rounded > 0 ? `+${text}` : `−${text}`;
}

export function shortCommit(commit: string | null | undefined): string {
  return commit ? commit.slice(0, 7) : '';
}

export const STATUS_LABELS: Record<ReinforceStatus, string> = {
  draft: 'Draft',
  running: 'Running',
  paused: 'Paused',
  completed: 'Completed',
  stopped: 'Stopped',
  failed: 'Failed',
};

export const PHASE_LABELS: Record<ReinforcePhase, string> = {
  setup: 'Setting up',
  baseline: 'Baseline',
  planning: 'Planning',
  building: 'Building',
  evaluating: 'Evaluating',
  learning: 'Learning',
  paused: 'Paused',
  done: 'Done',
  live: 'Live',
  improving: 'Improving',
  shadowing: 'Shadowing',
};

export function statusLabel(status: ReinforceStatus): string {
  return STATUS_LABELS[status] ?? status;
}

export function phaseLabel(phase: ReinforcePhase): string {
  return PHASE_LABELS[phase] ?? phase;
}

export function isActiveStatus(status: ReinforceStatus): boolean {
  return status === 'running' || status === 'paused';
}

// ───────────────────────────── iterations & time ─────────────────────────────

/** The iteration currently in progress (last one without endedAt), if the run is running. */
export function activeIteration(run: ReinforceRun): ReinforceIteration | null {
  if (run.status !== 'running') return null;
  const last = run.iterations[run.iterations.length - 1];
  return last && last.endedAt === null ? last : null;
}

/** Builder session to show live: the in-progress iteration's session, else the latest iteration that has one. */
export function latestSessionIteration(run: ReinforceRun): ReinforceIteration | null {
  for (let i = run.iterations.length - 1; i >= 0; i--) {
    if (run.iterations[i].sessionId) return run.iterations[i];
  }
  return null;
}

export function iterationDurationMs(it: ReinforceIteration, now: number): number {
  const end = it.endedAt ?? now;
  return Math.max(0, end - it.startedAt);
}

/** Working time: the sum of iteration durations (pauses between iterations don't count). */
export function runWorkingTimeMs(run: ReinforceRun, now: number): number {
  let total = 0;
  for (const it of run.iterations) {
    const end = it.endedAt ?? (run.status === 'running' ? now : it.startedAt);
    total += Math.max(0, end - it.startedAt);
  }
  return total;
}

/** Highest iteration index that is not the baseline (0 when only the baseline exists). */
export function completedIterationCount(run: ReinforceRun): number {
  return run.iterations.filter((it) => it.index > 0 && it.endedAt !== null).length;
}

export interface RunControls {
  start: boolean;
  pause: boolean;
  resume: boolean;
  stop: boolean;
  forceStop: boolean;
  edit: boolean;
  rerun: boolean;
  remove: boolean;
}

export function runControls(status: ReinforceStatus): RunControls {
  return {
    start: status === 'draft',
    pause: status === 'running',
    resume: status === 'paused',
    stop: status === 'running' || status === 'paused',
    forceStop: status === 'running',
    edit: status === 'draft',
    rerun: status === 'completed' || status === 'stopped' || status === 'failed',
    remove: status !== 'running',
  };
}

export function canRestoreIteration(run: ReinforceRun, it: ReinforceIteration): boolean {
  return run.status !== 'running' && !!it.commit && it.endedAt !== null;
}

// ───────────────────────────── phase pipeline ─────────────────────────────

export type PipelineStepId = 'setup' | 'plan' | 'build' | 'evaluate' | 'learn';
export type PipelineStepState = 'done' | 'active' | 'pending' | 'skipped' | 'idle';

export const PIPELINE_STEPS: readonly { id: PipelineStepId; label: string }[] = [
  { id: 'setup', label: 'Setup' },
  { id: 'plan', label: 'Plan' },
  { id: 'build', label: 'Build' },
  { id: 'evaluate', label: 'Evaluate' },
  { id: 'learn', label: 'Learn' },
];

/** Step index of a phase: baseline counts as Evaluate; paused/done have no step (-1). */
export function pipelineIndex(phase: ReinforcePhase): number {
  switch (phase) {
    case 'setup':
      return 0;
    case 'planning':
      return 1;
    case 'building':
      return 2;
    case 'baseline':
    case 'evaluating':
      return 3;
    case 'learning':
      return 4;
    default:
      return -1;
  }
}

export interface PipelineStepView {
  id: PipelineStepId;
  label: string;
  state: PipelineStepState;
}

export function pipelineSteps(status: ReinforceStatus, phase: ReinforcePhase): PipelineStepView[] {
  const active = status === 'running' ? pipelineIndex(phase) : -1;
  return PIPELINE_STEPS.map((step, i) => {
    let state: PipelineStepState;
    if (status === 'completed') state = 'done';
    else if (active < 0) state = 'idle';
    else if (i === active) state = 'active';
    else if (phase === 'baseline' && (i === 1 || i === 2)) state = 'skipped';
    else state = i < active ? 'done' : 'pending';
    return { ...step, state };
  });
}

/** HUD ring label (PLAN / BUILD / TEST / LEARN) that matches a phase, or null. */
export function hudLabelForPhase(phase: ReinforcePhase): 'plan' | 'build' | 'test' | 'learn' | null {
  switch (phase) {
    case 'planning':
      return 'plan';
    case 'building':
    case 'improving':
      return 'build';
    case 'baseline':
    case 'evaluating':
    case 'shadowing':
      return 'test';
    case 'learning':
      return 'learn';
    default:
      return null;
  }
}

// ───────────────────────────── score chart ─────────────────────────────

export interface ChartPoint {
  index: number;
  x: number;
  y: number;
  score: number;
  delta: number | null;
  kept: boolean | null;
  baseline: boolean;
}

export interface ChartTick {
  value: number;
  pos: number;
  label: string;
}

export interface ScoreChartModel {
  width: number;
  height: number;
  plot: { left: number; top: number; right: number; bottom: number };
  xMax: number;
  xTicks: ChartTick[];
  yTicks: ChartTick[];
  points: ChartPoint[];
  /** Polyline through every scored iteration */
  scorePath: string;
  /** Best-so-far step line (only improvements that were kept) */
  bestPath: string;
  targetY: number;
  /** In-progress iteration index and its x position */
  currentIndex: number | null;
  currentX: number | null;
}

export const CHART_PADDING = { left: 38, right: 18, top: 16, bottom: 28 } as const;

function round2(n: number): number {
  return Math.round(n * 100) / 100;
}

export function buildScoreChart(
  iterations: readonly ReinforceIteration[],
  opts: { width: number; height: number; targetScore: number; maxIterations: number; running: boolean },
): ScoreChartModel {
  const width = Math.max(120, opts.width);
  const height = Math.max(80, opts.height);
  const plot = {
    left: CHART_PADDING.left,
    top: CHART_PADDING.top,
    right: width - CHART_PADDING.right,
    bottom: height - CHART_PADDING.bottom,
  };
  const plotW = plot.right - plot.left;
  const plotH = plot.bottom - plot.top;
  const lastIndex = iterations.reduce((m, it) => Math.max(m, it.index), 0);
  const xMax = Math.max(1, opts.maxIterations, lastIndex);
  const xOf = (i: number) => round2(plot.left + (Math.min(Math.max(i, 0), xMax) / xMax) * plotW);
  const yOf = (v: number) => round2(plot.top + (1 - Math.min(Math.max(v, 0), 100) / 100) * plotH);

  const maxTicks = Math.max(2, Math.floor(plotW / 34));
  const step = Math.max(1, Math.ceil((xMax + 1) / maxTicks));
  const xTicks: ChartTick[] = [];
  for (let i = 0; i <= xMax; i += step) xTicks.push({ value: i, pos: xOf(i), label: i === 0 ? 'BASE' : String(i) });
  if (xTicks[xTicks.length - 1].value !== xMax && xMax - xTicks[xTicks.length - 1].value >= step / 2) {
    xTicks.push({ value: xMax, pos: xOf(xMax), label: String(xMax) });
  }
  const yTicks: ChartTick[] = [0, 25, 50, 75, 100].map((v) => ({ value: v, pos: yOf(v), label: String(v) }));

  const points: ChartPoint[] = iterations
    .filter((it) => it.score && Number.isFinite(it.score.total))
    .map((it) => ({
      index: it.index,
      x: xOf(it.index),
      y: yOf(it.score!.total),
      score: it.score!.total,
      delta: it.delta,
      kept: it.kept,
      baseline: it.index === 0,
    }))
    .sort((a, b) => a.index - b.index);

  const scorePath = points.map((p, i) => `${i === 0 ? 'M' : 'L'}${p.x} ${p.y}`).join(' ');

  const last = iterations.length > 0 ? iterations[iterations.length - 1] : null;
  const current = opts.running && last && last.endedAt === null ? last : null;
  const currentIndex = current ? current.index : null;
  const currentX = current ? xOf(current.index) : null;

  let bestPath = '';
  let best: number | null = null;
  let cursorX = 0;
  // §20: an iteration the audit blocked is never the best version, even when it was kept in place
  const blocked = new Set(iterations.filter((it) => it.audit?.blocking === true).map((it) => it.index));
  for (const p of points) {
    const qualifies = p.kept !== false && !blocked.has(p.index);
    if (best === null) {
      if (!qualifies) continue;
      best = p.score;
      cursorX = p.x;
      bestPath = `M${p.x} ${yOf(best)}`;
      continue;
    }
    if (p.x !== cursorX) {
      bestPath += ` H${p.x}`;
      cursorX = p.x;
    }
    if (qualifies && p.score > best) {
      best = p.score;
      bestPath += ` V${yOf(best)}`;
    }
  }
  if (best !== null && currentX !== null && currentX > cursorX) bestPath += ` H${currentX}`;

  return {
    width,
    height,
    plot,
    xMax,
    xTicks,
    yTicks,
    points,
    scorePath,
    bestPath,
    targetY: yOf(opts.targetScore),
    currentIndex,
    currentX,
  };
}

// ───────────────────────────── summaries & lists ─────────────────────────────

/** Run kind of a run, config or summary ('goal' when unset). */
export function runKind(value: { kind?: ReinforceKind } | { config: { kind?: ReinforceKind } } | null | undefined): ReinforceKind {
  if (!value) return 'goal';
  const kind = 'config' in value ? value.config?.kind : value.kind;
  return kind === 'live' ? 'live' : 'goal';
}

export function isLiveRun(run: ReinforceRun | ReinforceRunSummary | null | undefined): boolean {
  return runKind(run) === 'live';
}

/**
 * Summary of a run, matching the server's `GET /api/reinforce` rows: goal runs count finished-or-running iterations
 * after the baseline; LIVE runs count policy versions and carry the champion's rolling reward and version.
 */
export function toRunSummary(run: ReinforceRun): ReinforceRunSummary {
  const kind = runKind(run);
  const summary: ReinforceRunSummary = {
    id: run.id,
    title: run.title,
    status: run.status,
    phase: run.phase,
    workspace: run.config.workspace,
    iterations:
      kind === 'live' ? (run.live?.versions?.length ?? 0) : run.iterations.filter((it) => it.index >= 1).length,
    bestScore: run.bestScore,
    updatedAt: run.updatedAt,
    kind,
  };
  if (kind === 'live') {
    summary.liveReward = run.live?.metrics?.rollingReward ?? null;
    summary.championVersion = run.live?.championVersion ?? null;
  }
  return summary;
}

function summaryEqual(a: ReinforceRunSummary, b: ReinforceRunSummary): boolean {
  return (
    a.id === b.id &&
    a.title === b.title &&
    a.status === b.status &&
    a.phase === b.phase &&
    a.workspace === b.workspace &&
    a.iterations === b.iterations &&
    a.bestScore === b.bestScore &&
    a.updatedAt === b.updatedAt &&
    runKind(a) === runKind(b) &&
    (a.liveReward ?? null) === (b.liveReward ?? null) &&
    (a.championVersion ?? null) === (b.championVersion ?? null)
  );
}

/** Coerces a server run into a safe shape (arrays present), so views never crash on a partial LIVE/goal payload. */
export function normalizeRun(run: ReinforceRun): ReinforceRun {
  const iterationsOk = Array.isArray(run.iterations);
  const learningsOk = Array.isArray(run.learnings);
  const checksOk = Array.isArray(run.config.checks);
  if (iterationsOk && learningsOk && checksOk) return run;
  return {
    ...run,
    config: checksOk ? run.config : { ...run.config, checks: [] },
    iterations: iterationsOk ? run.iterations : [],
    learnings: learningsOk ? run.learnings : [],
  };
}

export interface SummaryFigures {
  kind: ReinforceKind;
  /** Headline number: best score (goal) or rolling reward (live) */
  value: string;
  /** What the number is, e.g. "Best score" / "Rolling reward" */
  valueLabel: string;
  /** 'up' / 'down' for a signed LIVE reward, null otherwise */
  tone: 'up' | 'down' | null;
  /** Short mono detail, e.g. "3 it" / "v2 · 4 versions" */
  detail: string;
}

/** Kind-aware numbers for run lists (sidebar, recent runs). */
export function summaryFigures(summary: ReinforceRunSummary): SummaryFigures {
  if (runKind(summary) === 'live') {
    const reward = summary.liveReward ?? null;
    const versions = summary.iterations;
    const champion = summary.championVersion ?? null;
    return {
      kind: 'live',
      value: formatReward(reward),
      valueLabel: 'Rolling reward',
      tone: reward === null || !Number.isFinite(reward) || reward === 0 ? null : reward > 0 ? 'up' : 'down',
      detail: `${champion !== null ? `v${champion}` : 'no champion'} · ${versions} ${versions === 1 ? 'version' : 'versions'}`,
    };
  }
  return {
    kind: 'goal',
    value: formatScore(summary.bestScore),
    valueLabel: 'Best score',
    tone: null,
    detail: `${summary.iterations} it`,
  };
}

/** Mean reward per step, signed: "+0.42", "−1.3", "±0"; '—' for null. */
export function formatReward(value: number | null | undefined): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return '—';
  const abs = Math.abs(value);
  const digits = abs >= 100 ? 0 : abs >= 10 ? 1 : 2;
  const fixed = abs.toFixed(digits);
  const text = fixed.includes('.') ? fixed.replace(/\.?0+$/, '') : fixed;
  if (text === '0') return '±0';
  return value > 0 ? `+${text}` : `−${text}`;
}

export function sortRunSummaries(list: ReinforceRunSummary[]): ReinforceRunSummary[] {
  return list.sort((a, b) => b.updatedAt - a.updatedAt);
}

/** Insert or replace; keeps updatedAt-desc order; returns the same array when nothing changed. */
export function upsertRunSummary(list: ReinforceRunSummary[], summary: ReinforceRunSummary): ReinforceRunSummary[] {
  const idx = list.findIndex((x) => x.id === summary.id);
  if (idx >= 0 && summaryEqual(list[idx], summary)) return list;
  const next = idx >= 0 ? list.map((x, i) => (i === idx ? summary : x)) : [...list, summary];
  return sortRunSummaries(next);
}

export interface RunGroup {
  label: string;
  items: ReinforceRunSummary[];
}

function startOfDayOffset(ms: number, days: number): number {
  const d = new Date(ms);
  d.setHours(0, 0, 0, 0);
  d.setDate(d.getDate() - days);
  return d.getTime();
}

/** Active (running/paused) runs first, then Today / Yesterday / Previous 7 days / Older. */
export function groupRunsByDate(list: readonly ReinforceRunSummary[], now: number = Date.now()): RunGroup[] {
  const today = startOfDayOffset(now, 0);
  const yesterday = startOfDayOffset(now, 1);
  const week = startOfDayOffset(now, 7);
  const groups: RunGroup[] = [
    { label: 'Active', items: [] },
    { label: 'Today', items: [] },
    { label: 'Yesterday', items: [] },
    { label: 'Previous 7 days', items: [] },
    { label: 'Older', items: [] },
  ];
  for (const item of [...list].sort((a, b) => b.updatedAt - a.updatedAt)) {
    if (isActiveStatus(item.status)) groups[0].items.push(item);
    else if (item.updatedAt >= today) groups[1].items.push(item);
    else if (item.updatedAt >= yesterday) groups[2].items.push(item);
    else if (item.updatedAt >= week) groups[3].items.push(item);
    else groups[4].items.push(item);
  }
  return groups.filter((g) => g.items.length > 0);
}

// ───────────────────────────── routing ─────────────────────────────

/** `#/reinforce` → { runId: null }, `#/reinforce/<id>` → { runId }; anything else → null. */
export function parseReinforceHash(hash: string): { runId: string | null } | null {
  const m = /^#?\/?reinforce(?:\/([^/?#]+))?\/?$/.exec(hash.trim());
  if (!m) return null;
  if (!m[1]) return { runId: null };
  try {
    return { runId: decodeURIComponent(m[1]) };
  } catch {
    return { runId: m[1] };
  }
}

export function reinforceHash(runId: string | null): string {
  return runId ? `#/reinforce/${encodeURIComponent(runId)}` : '#/reinforce';
}

// ───────────────────────────── child session transcripts ─────────────────────────────

type SessionEvent = Extract<
  ServerEvent,
  { type: 'message_added' | 'message_delta' | 'message_updated' | 'messages_replaced' | 'todos_updated' | 'usage' }
>;

/** Session id of a transcript-affecting event, or null for other events. */
export function sessionEventTarget(e: ServerEvent): string | null {
  switch (e.type) {
    case 'message_added':
    case 'message_delta':
    case 'message_updated':
    case 'messages_replaced':
    case 'todos_updated':
    case 'usage':
      return e.sessionId;
    default:
      return null;
  }
}

function findMessageIndex(messages: readonly ChatMessage[], id: string): number {
  for (let i = messages.length - 1; i >= 0; i--) if (messages[i].id === id) return i;
  return -1;
}

/** Applies a session event to a loaded session; returns the same object when nothing changed. */
export function applySessionEvent(session: Session, e: ServerEvent): Session {
  if (sessionEventTarget(e) !== session.id) return session;
  const ev = e as SessionEvent;
  switch (ev.type) {
    case 'message_added': {
      if (findMessageIndex(session.messages, ev.message.id) >= 0) return session;
      return { ...session, messages: [...session.messages, ev.message] };
    }
    case 'message_delta': {
      if (!ev.content && !ev.thinking) return session;
      const idx = findMessageIndex(session.messages, ev.messageId);
      if (idx < 0) return session;
      const msg = session.messages[idx];
      if (msg.role !== 'assistant') return session;
      const updated: AssistantMessage = {
        ...msg,
        content: ev.content ? msg.content + ev.content : msg.content,
        thinking: ev.thinking ? msg.thinking + ev.thinking : msg.thinking,
      };
      const messages = session.messages.slice();
      messages[idx] = updated;
      return { ...session, messages };
    }
    case 'message_updated': {
      const idx = findMessageIndex(session.messages, ev.message.id);
      const messages = session.messages.slice();
      if (idx >= 0) messages[idx] = ev.message;
      else messages.push(ev.message);
      return { ...session, messages };
    }
    case 'messages_replaced':
      return { ...session, messages: ev.messages };
    case 'todos_updated':
      return { ...session, todos: ev.todos };
    case 'usage':
      return { ...session, lastUsage: ev.usage };
    default:
      return session;
  }
}

/** Check kind for a result's check id (from the run config), if known. */
export function checkKindOf(config: ReinforceConfig, checkId: string): ReinforceCheck['kind'] | null {
  return config.checks.find((c) => c.id === checkId)?.kind ?? null;
}
