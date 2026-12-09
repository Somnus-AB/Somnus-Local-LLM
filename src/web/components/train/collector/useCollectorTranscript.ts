import { useCallback, useEffect, useState } from 'react';
import type { ServerEvent, Session } from '../../../../shared/protocol';
import { ApiError } from '../../../api/rest';
import { trainingApi } from '../../../api/trainingApi';
import { socket } from '../../../api/ws';
import { errorMessage } from '../../../lib/format';
import { applySessionEvent, sessionEventTarget } from '../../reinforce/reinforceLogic';

export interface CollectorTranscript {
  session: Session | null;
  error: string | null;
  loading: boolean;
  reload: () => void;
}

/**
 * Loads the hidden code session that builds / revises a collector and keeps it live: subscribes to the session over
 * the WebSocket, buffers transcript events while the REST load is in flight and applies them afterwards (the same
 * reducer the Reinforce transcripts use). Reloads after a reconnect, since events may have been missed.
 */
export function useCollectorTranscript(sessionId: string | null): CollectorTranscript {
  const [session, setSession] = useState<Session | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [attempt, setAttempt] = useState(0);
  const reload = useCallback(() => setAttempt((n) => n + 1), []);

  useEffect(() => {
    if (!sessionId) {
      setSession(null);
      setError(null);
      setLoading(false);
      return;
    }
    let cancelled = false;
    let current: Session | null = null;
    let buffer: ServerEvent[] | null = [];
    setSession((prev) => (prev && prev.id === sessionId ? prev : null));
    setError(null);
    setLoading(true);

    const off = socket.onEvent((e) => {
      if (cancelled) return;
      if (e.type === 'session_deleted' && e.sessionId === sessionId) {
        buffer = null;
        current = null;
        setSession(null);
        setLoading(false);
        setError('The build session was deleted.');
        return;
      }
      if (sessionEventTarget(e) !== sessionId) return;
      if (buffer) {
        // Deltas are superseded by the final message_updated; keep the buffer small.
        if (e.type !== 'message_delta') buffer.push(e);
        return;
      }
      if (!current) return;
      const next = applySessionEvent(current, e);
      if (next !== current) {
        current = next;
        setSession(next);
      }
    });
    socket.send({ type: 'subscribe', sessionId });

    trainingApi
      .getCollectorSession(sessionId)
      .then((loaded) => {
        if (cancelled) return;
        if (!loaded || typeof loaded.id !== 'string' || !Array.isArray(loaded.messages)) {
          throw new Error('Unexpected response from the server.');
        }
        let next = loaded;
        for (const ev of buffer ?? []) next = applySessionEvent(next, ev);
        buffer = null;
        current = next;
        setSession(next);
        setLoading(false);
      })
      .catch((err: unknown) => {
        if (cancelled) return;
        buffer = null;
        setLoading(false);
        setError(err instanceof ApiError && err.status === 404 ? 'The build session no longer exists.' : errorMessage(err));
      });

    return () => {
      cancelled = true;
      off();
    };
  }, [sessionId, attempt]);

  useEffect(() => {
    if (!sessionId) return;
    let wasConnected = socket.isConnected();
    return socket.onStatus((connected) => {
      if (connected && !wasConnected) reload();
      wasConnected = connected;
    });
  }, [sessionId, reload]);

  return { session, error, loading, reload };
}
