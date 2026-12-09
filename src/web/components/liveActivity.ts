import { useEffect, useSyncExternalStore } from 'react';
import type {
  BrowserInfoResponse,
  ReinforceRunSummary,
  ServerEvent,
  TerminalInfo,
  TrainingJob,
} from '../../shared/protocol';
import { request } from '../api/rest';
import { socket } from '../api/ws';

/**
 * Live indicators for the app chrome — sidebar section "running" dots and header panel badges — derived from the
 * server events every client receives plus a REST snapshot on (re)connect. The feature stores own the real data;
 * this module only answers "is anything running?" and "how many?".
 */

export interface LiveActivity {
  /** runId → true while that Reinforce run is running */
  readonly reinforce: Readonly<Record<string, true>>;
  /** jobId → true while that training job is running */
  readonly training: Readonly<Record<string, true>>;
  /** All terminals known to the server */
  readonly terminals: readonly TerminalInfo[];
  /** sessionId → console error count of the session's agent browser */
  readonly consoleErrors: Readonly<Record<string, number>>;
}

export const EMPTY_LIVE_ACTIVITY: LiveActivity = { reinforce: {}, training: {}, terminals: [], consoleErrors: {} };

// ───────────────────────────── pure reducers ─────────────────────────────

function withFlag(map: Readonly<Record<string, true>>, id: string, on: boolean): Readonly<Record<string, true>> {
  if (on === (map[id] === true)) return map;
  const next: Record<string, true> = { ...map };
  if (on) next[id] = true;
  else delete next[id];
  return next;
}

function flagsFrom(items: readonly { id: string; status: string }[]): Record<string, true> {
  const out: Record<string, true> = {};
  for (const item of items) if (item && typeof item.id === 'string' && item.status === 'running') out[item.id] = true;
  return out;
}

function sameFlags(a: Readonly<Record<string, true>>, b: Readonly<Record<string, true>>): boolean {
  const ak = Object.keys(a);
  if (ak.length !== Object.keys(b).length) return false;
  return ak.every((k) => b[k] === true);
}

export function applyLiveEvent(state: LiveActivity, event: ServerEvent): LiveActivity {
  switch (event.type) {
    case 'reinforce_updated': {
      const reinforce = withFlag(state.reinforce, event.run.id, event.run.status === 'running');
      return reinforce === state.reinforce ? state : { ...state, reinforce };
    }
    case 'reinforce_deleted': {
      const reinforce = withFlag(state.reinforce, event.runId, false);
      return reinforce === state.reinforce ? state : { ...state, reinforce };
    }
    case 'training_updated': {
      const training = withFlag(state.training, event.job.id, event.job.status === 'running');
      return training === state.training ? state : { ...state, training };
    }
    case 'terminals_updated':
      return Array.isArray(event.terminals) ? { ...state, terminals: event.terminals } : state;
    case 'browser_state':
      return withConsoleErrors(state, event.state.sessionId, event.state.consoleErrorCount);
    default:
      return state;
  }
}

export function withReinforceRuns(state: LiveActivity, runs: readonly Pick<ReinforceRunSummary, 'id' | 'status'>[]): LiveActivity {
  const reinforce = flagsFrom(runs);
  return sameFlags(reinforce, state.reinforce) ? state : { ...state, reinforce };
}

export function withTrainingJobs(state: LiveActivity, jobs: readonly Pick<TrainingJob, 'id' | 'status'>[]): LiveActivity {
  const training = flagsFrom(jobs);
  return sameFlags(training, state.training) ? state : { ...state, training };
}

/** Replace the terminals of one session with a fresh REST listing. */
export function withSessionTerminals(state: LiveActivity, sessionId: string, terminals: readonly TerminalInfo[]): LiveActivity {
  const others = state.terminals.filter((t) => t.sessionId !== sessionId);
  return { ...state, terminals: [...others, ...terminals.filter((t) => t && t.sessionId === sessionId)] };
}

export function withConsoleErrors(state: LiveActivity, sessionId: string, count: number): LiveActivity {
  const n = Number.isFinite(count) && count > 0 ? Math.floor(count) : 0;
  if ((state.consoleErrors[sessionId] ?? 0) === n) return state;
  const consoleErrors = { ...state.consoleErrors };
  if (n > 0) consoleErrors[sessionId] = n;
  else delete consoleErrors[sessionId];
  return { ...state, consoleErrors };
}

export function countRunningTerminals(state: LiveActivity, sessionId: string | null): number {
  if (!sessionId) return 0;
  let n = 0;
  for (const t of state.terminals) if (t.sessionId === sessionId && t.status === 'running') n++;
  return n;
}

function hasAny(map: Readonly<Record<string, true>>): boolean {
  for (const _ in map) return true;
  return false;
}

// ───────────────────────────── module store ─────────────────────────────

let current: LiveActivity = EMPTY_LIVE_ACTIVITY;
/** Incremented on every reconnect so per-session snapshots are refetched */
let connectEpoch = 0;
let started = false;
const listeners = new Set<() => void>();

function publish(next: LiveActivity, force = false): void {
  if (next === current && !force) return;
  current = next;
  for (const listener of listeners) listener();
}

async function loadFeatureSnapshot(): Promise<void> {
  const [runs, jobs] = await Promise.allSettled([
    request<ReinforceRunSummary[]>('GET', '/api/reinforce'),
    request<TrainingJob[]>('GET', '/api/training/jobs'),
  ]);
  let next = current;
  if (runs.status === 'fulfilled' && Array.isArray(runs.value)) next = withReinforceRuns(next, runs.value);
  if (jobs.status === 'fulfilled' && Array.isArray(jobs.value)) next = withTrainingJobs(next, jobs.value);
  publish(next);
}

function start(): void {
  if (started || typeof window === 'undefined') return;
  started = true;
  socket.onEvent((event) => publish(applyLiveEvent(current, event)));
  let connected = socket.isConnected();
  socket.onStatus((isConnected) => {
    if (isConnected && !connected) {
      connectEpoch++;
      publish(current, true);
      void loadFeatureSnapshot();
    }
    connected = isConnected;
  });
  if (connected) void loadFeatureSnapshot();
}

function subscribe(listener: () => void): () => void {
  start();
  listeners.add(listener);
  return () => {
    listeners.delete(listener);
  };
}

const getEpoch = (): number => connectEpoch;
const serverFalse = (): boolean => false;
const serverZero = (): number => 0;

// ───────────────────────────── hooks ─────────────────────────────

/** True while at least one Reinforce run is running. */
export function useReinforceActive(): boolean {
  return useSyncExternalStore(subscribe, () => hasAny(current.reinforce), serverFalse);
}

/** True while at least one training job is running. */
export function useTrainingActive(): boolean {
  return useSyncExternalStore(subscribe, () => hasAny(current.training), serverFalse);
}

/** Running terminals of a session (REST snapshot per session/reconnect, then live `terminals_updated`). */
export function useRunningTerminalCount(sessionId: string | null): number {
  const epoch = useSyncExternalStore(subscribe, getEpoch, serverZero);
  useEffect(() => {
    if (!sessionId) return;
    let cancelled = false;
    request<TerminalInfo[]>('GET', `/api/terminals?sessionId=${encodeURIComponent(sessionId)}`)
      .then((list) => {
        if (!cancelled && Array.isArray(list)) publish(withSessionTerminals(current, sessionId, list));
      })
      .catch(() => {
        // Terminal API unavailable: the badge relies on live events only.
      });
    return () => {
      cancelled = true;
    };
  }, [sessionId, epoch]);
  return useSyncExternalStore(subscribe, () => countRunningTerminals(current, sessionId), serverZero);
}

/** Console errors of a session's agent browser (REST snapshot, then live `browser_state`). */
export function useConsoleErrorCount(sessionId: string | null): number {
  const epoch = useSyncExternalStore(subscribe, getEpoch, serverZero);
  useEffect(() => {
    if (!sessionId) return;
    let cancelled = false;
    request<BrowserInfoResponse>('GET', `/api/browser/${encodeURIComponent(sessionId)}`)
      .then((info) => {
        if (!cancelled && info?.state) publish(withConsoleErrors(current, sessionId, info.state.consoleErrorCount));
      })
      .catch(() => {
        // Browser API unavailable: the badge relies on live events only.
      });
    return () => {
      cancelled = true;
    };
  }, [sessionId, epoch]);
  return useSyncExternalStore(subscribe, () => (sessionId ? (current.consoleErrors[sessionId] ?? 0) : 0), serverZero);
}
