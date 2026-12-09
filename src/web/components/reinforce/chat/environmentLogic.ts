/**
 * Pure helpers for a run's managed environment processes (SPEC-PHASE3.md §11.2 / §11.4): status chips, the metrics
 * strip summary, the SETTINGS list editor (defaults, validation, normalization) and which sessions the CONSOLES tab
 * shows. No React / DOM dependencies.
 */
import type { ReinforceRun } from '../../../../shared/protocol';
import type { EnvironmentProcessSpec, EnvironmentProcessState, EnvironmentProcessStatus } from '../../../../shared/reinforce';
import { randomId } from '../../../lib/ids';
import { activeBuilder } from '../live/liveLogic';
import { activeIteration, runKind } from '../reinforceLogic';

export type EnvTone = 'success' | 'warning' | 'danger' | 'default';

export type EnvChip = 'READY' | 'STARTING' | 'CRASHED' | 'RESTARTING' | 'FAILED' | 'STOPPED' | 'EXTERNAL';

export interface EnvStatusView {
  chip: EnvChip;
  tone: EnvTone;
}

const STATUS_VIEWS: Record<EnvironmentProcessStatus, EnvStatusView> = {
  ready: { chip: 'READY', tone: 'success' },
  starting: { chip: 'STARTING', tone: 'warning' },
  restarting: { chip: 'RESTARTING', tone: 'warning' },
  crashed: { chip: 'CRASHED', tone: 'danger' },
  failed: { chip: 'FAILED', tone: 'danger' },
  stopped: { chip: 'STOPPED', tone: 'default' },
};

/** Status chip of one process; no state yet → STOPPED; a ready process that was already running outside → EXTERNAL. */
export function envStatusView(state: EnvironmentProcessState | null | undefined): EnvStatusView {
  if (!state) return STATUS_VIEWS.stopped;
  if (state.external && (state.status === 'ready' || state.status === 'starting')) return { chip: 'EXTERNAL', tone: 'success' };
  return STATUS_VIEWS[state.status] ?? STATUS_VIEWS.stopped;
}

export interface EnvProcessRow {
  id: string;
  spec: EnvironmentProcessSpec | null;
  state: EnvironmentProcessState | null;
  name: string;
  view: EnvStatusView;
}

function isSpec(value: unknown): value is EnvironmentProcessSpec {
  return !!value && typeof value === 'object' && typeof (value as EnvironmentProcessSpec).id === 'string';
}

function isState(value: unknown): value is EnvironmentProcessState {
  return (
    !!value &&
    typeof value === 'object' &&
    typeof (value as EnvironmentProcessState).id === 'string' &&
    typeof (value as EnvironmentProcessState).status === 'string'
  );
}

/**
 * Configured processes joined with their live state, in config order. States without a spec (a process that was just
 * removed from the config but is still shutting down) are listed after them.
 */
export function environmentRows(
  specs: readonly EnvironmentProcessSpec[] | null | undefined,
  states: readonly EnvironmentProcessState[] | null | undefined,
): EnvProcessRow[] {
  const specList = Array.isArray(specs) ? specs.filter(isSpec) : [];
  const stateList = Array.isArray(states) ? states.filter(isState) : [];
  const byId = new Map(stateList.map((s) => [s.id, s] as const));
  const rows: EnvProcessRow[] = specList.map((spec, i) => {
    const state = byId.get(spec.id) ?? null;
    return { id: spec.id, spec, state, name: spec.name.trim() || `Process ${i + 1}`, view: envStatusView(state) };
  });
  const known = new Set(specList.map((s) => s.id));
  for (const state of stateList) {
    if (known.has(state.id) || state.status === 'stopped') continue;
    rows.push({ id: state.id, spec: null, state, name: state.id, view: envStatusView(state) });
  }
  return rows;
}

export interface EnvSummary {
  /** Metric label, e.g. "Desk" or "Environment" */
  label: string;
  /** Metric value, e.g. "Ready" / "2/2 ready" / "Failed" */
  value: string;
  /** Detail under the value, e.g. "3 restarts" / "feed crashed" */
  sub: string | null;
  tone: EnvTone;
  /** One-line text, e.g. "DESK ● READY" / "2/2 READY" / "FEED ● CRASHED" */
  text: string;
}

function title(chip: EnvChip): string {
  return chip.charAt(0) + chip.slice(1).toLowerCase();
}

const TONE_RANK: Record<EnvTone, number> = { danger: 3, warning: 2, success: 1, default: 0 };

/** Environment status for the metrics strip; null when the run has no managed processes. */
export function environmentSummary(
  specs: readonly EnvironmentProcessSpec[] | null | undefined,
  states: readonly EnvironmentProcessState[] | null | undefined,
): EnvSummary | null {
  const rows = environmentRows(specs, states);
  if (rows.length === 0) return null;
  const restarts = rows.reduce((n, r) => n + (r.state?.restarts ?? 0), 0);
  const restartsText = restarts > 0 ? `${restarts} ${restarts === 1 ? 'restart' : 'restarts'}` : null;

  if (rows.length === 1) {
    const [row] = rows;
    return {
      label: row.name,
      value: title(row.view.chip),
      sub: row.state?.error ? row.state.error : restartsText,
      tone: row.view.tone,
      text: `${row.name.toUpperCase()} ● ${row.view.chip}`,
    };
  }

  const worst = rows.reduce((a, b) => (TONE_RANK[b.view.tone] > TONE_RANK[a.view.tone] ? b : a));
  const ready = rows.filter((r) => r.view.tone === 'success').length;
  if (worst.view.tone === 'danger' || worst.view.tone === 'warning') {
    return {
      label: 'Environment',
      value: `${ready}/${rows.length} ready`,
      sub: `${worst.name} ${worst.view.chip.toLowerCase()}`,
      tone: worst.view.tone,
      text: `${worst.name.toUpperCase()} ● ${worst.view.chip}`,
    };
  }
  return {
    label: 'Environment',
    value: `${ready}/${rows.length} ready`,
    sub: restartsText,
    tone: ready === rows.length ? 'success' : 'default',
    text: `${ready}/${rows.length} READY`,
  };
}

export interface EnvButtons {
  start: boolean;
  stop: boolean;
  restart: boolean;
  /** §14.2: build (when a build command is set) + restart where the code changed */
  rebuild: boolean;
  /** Why STOP is unavailable for a process the app didn't start */
  stopHint: string | null;
}

/** Which of START / STOP / RESTART / REBUILD make sense for a process in its current state. */
export function envButtons(state: EnvironmentProcessState | null | undefined): EnvButtons {
  const status = state?.status ?? 'stopped';
  const external = !!state?.external;
  const active = status === 'ready' || status === 'starting' || status === 'restarting';
  const restart = !external && status !== 'starting' && status !== 'restarting';
  return {
    start: !active,
    stop: active && !external,
    restart,
    rebuild: restart,
    stopHint: external ? 'Started outside the app — stop it where it runs' : null,
  };
}

// ───────────────────────────── changed code (§14.2) ─────────────────────────────

export interface CodeChangeView {
  chip: 'CODE CHANGED SINCE START';
  /** changed files when the server counted them */
  files: number | null;
  /** "3 files" */
  sub: string | null;
  title: string;
}

/**
 * "CODE CHANGED SINCE START" for a process whose code root changed after it started, read from the optional
 * `codeChanged` / `changedFiles` fields the server reports on the process state; null otherwise (older servers
 * never set them).
 */
export function codeChangeView(state: EnvironmentProcessState | null | undefined): CodeChangeView | null {
  if (!state || state.codeChanged !== true) return null;
  const files: unknown = state.changedFiles;
  const n = typeof files === 'number' && Number.isFinite(files) && files >= 0 ? Math.floor(files) : null;
  const sub = n === null ? null : `${n} ${n === 1 ? 'file' : 'files'}`;
  return {
    chip: 'CODE CHANGED SINCE START',
    files: n,
    sub,
    title: `Its code changed since it started${sub ? ` (${sub})` : ''} — it may be running old code. REBUILD builds and restarts it.`,
  };
}

// ───────────────────────────── SETTINGS editor ─────────────────────────────

export const ENV_LIMITS = {
  readyTimeoutSeconds: { min: 1, max: 3600, default: 60 },
  nameChars: 60,
} as const;

/** A new process with sensible defaults and a unique id / name. */
export function newEnvironmentSpec(existing: readonly EnvironmentProcessSpec[] = []): EnvironmentProcessSpec {
  const ids = new Set(existing.map((s) => s.id));
  let id = randomId('env', 8);
  while (ids.has(id)) id = randomId('env', 8);
  const names = new Set(existing.map((s) => s.name.trim().toLowerCase()));
  let name = existing.length === 0 ? 'server' : `server ${existing.length + 1}`;
  for (let n = existing.length + 2; names.has(name.toLowerCase()); n++) name = `server ${n}`;
  return {
    id,
    name,
    command: '',
    cwd: null,
    readyUrl: null,
    readyPattern: null,
    readyTimeoutSeconds: ENV_LIMITS.readyTimeoutSeconds.default,
    restartOnExit: true,
    keepRunningWhenPaused: true,
    buildCommand: null,
    hotReload: false,
  };
}

function trimOrNull(value: string | null | undefined): string | null {
  if (typeof value !== 'string') return null;
  const t = value.trim();
  return t ? t : null;
}

/**
 * Trimmed text, empty optional fields → null, clamped timeout, missing / duplicate ids regenerated; the §14.2 fields
 * are always written out (`buildCommand` null when empty, `hotReload` false unless set).
 */
export function normalizeEnvironmentSpecs(specs: readonly EnvironmentProcessSpec[]): EnvironmentProcessSpec[] {
  const seen = new Set<string>();
  const L = ENV_LIMITS.readyTimeoutSeconds;
  return specs.map((spec, i) => {
    let id = typeof spec.id === 'string' ? spec.id.trim() : '';
    while (!id || seen.has(id)) id = randomId('env', 8);
    seen.add(id);
    const timeout = Number(spec.readyTimeoutSeconds);
    return {
      id,
      name: (spec.name ?? '').trim().slice(0, ENV_LIMITS.nameChars) || `process ${i + 1}`,
      command: (spec.command ?? '').trim(),
      cwd: trimOrNull(spec.cwd)?.replace(/^\.[\\/]/, '') || null,
      readyUrl: trimOrNull(spec.readyUrl),
      readyPattern: trimOrNull(spec.readyPattern),
      readyTimeoutSeconds: Number.isFinite(timeout) ? Math.min(L.max, Math.max(L.min, Math.round(timeout))) : L.default,
      restartOnExit: spec.restartOnExit !== false,
      keepRunningWhenPaused: spec.keepRunningWhenPaused !== false,
      buildCommand: trimOrNull(spec.buildCommand),
      hotReload: spec.hotReload === true,
    };
  });
}

export type EnvField = 'name' | 'command' | 'cwd' | 'readyUrl' | 'readyTimeoutSeconds';

export interface EnvIssue {
  index: number;
  field: EnvField;
  message: string;
}

/** Problems that block SAVE, per process and field. */
export function validateEnvironmentSpecs(specs: readonly EnvironmentProcessSpec[]): EnvIssue[] {
  const issues: EnvIssue[] = [];
  const names = new Map<string, number>();
  specs.forEach((spec, index) => {
    const label = spec.name.trim() || `Process ${index + 1}`;
    const name = spec.name.trim();
    if (!name) issues.push({ index, field: 'name', message: `Process ${index + 1}: give it a name.` });
    else if (names.has(name.toLowerCase())) issues.push({ index, field: 'name', message: `${label}: another process has this name.` });
    else names.set(name.toLowerCase(), index);

    if (!spec.command.trim()) issues.push({ index, field: 'command', message: `${label}: enter the command that starts it.` });

    const cwd = spec.cwd?.trim() ?? '';
    if (cwd) {
      if (/^(?:[a-zA-Z]:[\\/]|[\\/]|~)/.test(cwd)) {
        issues.push({ index, field: 'cwd', message: `${label}: the working folder must be relative to the project folder.` });
      } else if (cwd.split(/[\\/]/).includes('..')) {
        issues.push({ index, field: 'cwd', message: `${label}: the working folder must stay inside the project folder.` });
      }
    }

    const url = spec.readyUrl?.trim() ?? '';
    if (url) {
      let ok = false;
      try {
        const parsed = new URL(url);
        ok = parsed.protocol === 'http:' || parsed.protocol === 'https:';
      } catch {
        ok = false;
      }
      if (!ok) issues.push({ index, field: 'readyUrl', message: `${label}: the ready URL must start with http:// or https://.` });
    }

    const t = Number(spec.readyTimeoutSeconds);
    const L = ENV_LIMITS.readyTimeoutSeconds;
    if (!Number.isFinite(t) || t < L.min || t > L.max) {
      issues.push({ index, field: 'readyTimeoutSeconds', message: `${label}: the ready timeout must be ${L.min}–${L.max} seconds.` });
    }
  });
  return issues;
}

/** Compact display value of an environment list (proposed patches, config_changed rows). */
export function describeEnvironment(specs: readonly EnvironmentProcessSpec[] | null | undefined): string {
  const list = Array.isArray(specs) ? specs.filter(isSpec) : [];
  if (list.length === 0) return 'no processes';
  return `${list.length} · ${list.map((s) => `${s.name}${s.command ? ` (${s.command})` : ''}`).join(', ')}`;
}

// ───────────────────────────── CONSOLES sessions ─────────────────────────────

export interface BuilderSessionRef {
  sessionId: string;
  /** e.g. "Policy v3" / "Iteration #4" */
  label: string;
  /** It is working right now */
  active: boolean;
}

/** The builder child session CONSOLES shows: the active one, else the most recent one. */
export function latestBuilderSession(run: ReinforceRun): BuilderSessionRef | null {
  if (runKind(run) === 'live') {
    const active = activeBuilder(run);
    if (active) return { sessionId: active.sessionId, label: `Policy v${active.version}`, active: true };
    const latest = [...(run.live?.versions ?? [])].filter((v) => v.sessionId).sort((a, b) => b.version - a.version)[0];
    return latest?.sessionId ? { sessionId: latest.sessionId, label: `Policy v${latest.version}`, active: false } : null;
  }
  const current = run.status === 'running' ? activeIteration(run) : null;
  const pick =
    current?.sessionId
      ? current
      : [...run.iterations].filter((it) => it.sessionId).sort((a, b) => b.index - a.index)[0];
  if (!pick?.sessionId) return null;
  return {
    sessionId: pick.sessionId,
    label: pick.index === 0 ? 'Baseline' : `Iteration #${pick.index}`,
    active: pick === current,
  };
}
