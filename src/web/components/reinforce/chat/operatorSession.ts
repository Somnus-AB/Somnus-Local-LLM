import { create } from 'zustand';
import type { ServerEvent, Session } from '../../../../shared/protocol';
import { reinforceApi } from '../../../api/reinforceApi';
import { socket } from '../../../api/ws';
import { errorMessage } from '../../../lib/format';
import { sessionEventTarget } from '../reinforceLogic';
import { applyOperatorEvent, capOperatorSession } from './operatorLogic';

/**
 * Operator session store (SPEC-PHASE3.md §11.1 / §11.4). Keeps the hidden operator Code session of each open run chat
 * loaded (GET /api/sessions/:id) and live: it follows message_added / message_delta / message_updated /
 * messages_replaced for those session ids only, appends deltas immutably and caps what it keeps. The runtime state
 * (running, status line, pending permission) comes from the main store, which records `session_state` for every
 * session.
 */

export interface OperatorSessionState {
  sessions: Record<string, Session>;
  errors: Record<string, string>;
  /** Keep a session loaded and live while mounted; returns the release function. */
  retain(sessionId: string): () => void;
  reload(sessionId: string): Promise<void>;
}

let installed = false;
const retainCounts = new Map<string, number>();
/** Events that arrive while a session is loading (deltas are dropped: the loaded copy or message_updated has them). */
const buffers = new Map<string, ServerEvent[]>();
const loading = new Map<string, Promise<void>>();

function omitKey<T>(record: Record<string, T>, key: string): Record<string, T> {
  if (!(key in record)) return record;
  const next = { ...record };
  delete next[key];
  return next;
}

export const useOperatorSession = create<OperatorSessionState>()((set, get) => ({
  sessions: {},
  errors: {},

  retain(sessionId) {
    install();
    retainCounts.set(sessionId, (retainCounts.get(sessionId) ?? 0) + 1);
    socket.send({ type: 'subscribe', sessionId });
    if (!get().sessions[sessionId] && !loading.has(sessionId)) void get().reload(sessionId);
    let released = false;
    return () => {
      if (released) return;
      released = true;
      const n = (retainCounts.get(sessionId) ?? 1) - 1;
      if (n > 0) {
        retainCounts.set(sessionId, n);
        return;
      }
      retainCounts.delete(sessionId);
      buffers.delete(sessionId);
      // Released sessions are dropped (an operator transcript can be large); reopening the run loads it again.
      set((s) => ({ sessions: omitKey(s.sessions, sessionId), errors: omitKey(s.errors, sessionId) }));
    };
  },

  reload(sessionId) {
    const existing = loading.get(sessionId);
    if (existing) return existing;
    buffers.set(sessionId, []);
    if (get().errors[sessionId]) set((s) => ({ errors: omitKey(s.errors, sessionId) }));
    const promise = reinforceApi
      .getSession(sessionId)
      .then((session) => {
        const buffered = buffers.get(sessionId) ?? [];
        buffers.delete(sessionId);
        if (!session || typeof session.id !== 'string' || !Array.isArray(session.messages)) {
          throw new Error('Unexpected response from the server.');
        }
        if (!retainCounts.has(sessionId)) return;
        let next = capOperatorSession(session);
        for (const ev of buffered) next = applyOperatorEvent(next, ev);
        set((s) => ({ sessions: { ...s.sessions, [sessionId]: next } }));
      })
      .catch((err: unknown) => {
        buffers.delete(sessionId);
        if (!retainCounts.has(sessionId)) return;
        const status = (err as { status?: unknown } | null)?.status;
        const message = status === 404 ? 'The operator session no longer exists.' : errorMessage(err);
        set((s) => ({ errors: { ...s.errors, [sessionId]: message } }));
      })
      .finally(() => {
        loading.delete(sessionId);
      });
    loading.set(sessionId, promise);
    return promise;
  },
}));

function install(): void {
  if (installed) return;
  installed = true;
  socket.onEvent(handleOperatorEvent);
  let wasConnected = socket.isConnected();
  socket.onStatus((connected) => {
    const reconnected = connected && !wasConnected;
    wasConnected = connected;
    if (!reconnected) return;
    // Events may have been missed while disconnected.
    for (const sessionId of retainCounts.keys()) {
      socket.send({ type: 'subscribe', sessionId });
      void useOperatorSession.getState().reload(sessionId);
    }
  });
}

/** WebSocket events → retained operator sessions. Exported for tests. */
export function handleOperatorEvent(e: ServerEvent): void {
  if (e.type === 'session_deleted') {
    if (!retainCounts.has(e.sessionId)) return;
    buffers.delete(e.sessionId);
    useOperatorSession.setState((s) => ({
      sessions: omitKey(s.sessions, e.sessionId),
      errors: { ...s.errors, [e.sessionId]: 'The operator session was deleted.' },
    }));
    return;
  }
  const sessionId = sessionEventTarget(e);
  if (!sessionId || !retainCounts.has(sessionId)) return;
  const buffer = buffers.get(sessionId);
  if (buffer) {
    if (e.type !== 'message_delta') buffer.push(e);
    return;
  }
  const session = useOperatorSession.getState().sessions[sessionId];
  if (!session) return;
  const next = applyOperatorEvent(session, e);
  if (next !== session) useOperatorSession.setState((s) => ({ sessions: { ...s.sessions, [sessionId]: next } }));
}

/** Test helper: resets module state and the store. */
export function resetOperatorSessionsForTests(): void {
  installed = false;
  retainCounts.clear();
  buffers.clear();
  loading.clear();
  useOperatorSession.setState({ sessions: {}, errors: {} });
}
