import type { ClientMessage, ServerEvent } from '../../shared/protocol';

/**
 * WebSocket client (SPEC.md §5.3 / §11.3): single connection to `/ws`, auto-reconnect with backoff 0.5→5 s,
 * heartbeat pings, and an outbox for messages sent while disconnected (flushed on reconnect).
 *
 * Outbox policy (messages sent while disconnected):
 * - `ping` and `browser_input` are dropped — replaying stale mouse/keyboard input later would act on a page that
 *   has changed in the meantime;
 * - `terminal_resize` (per terminal) and `browser_watch` (per session) keep only the latest value;
 * - `subscribe`, `abort` and `force_stop` are sent at most once per session.
 * Feature stores that keep server-side registrations (e.g. browser watchers, which the server drops when a socket
 * closes) should re-send them from `onStatus(true)`.
 */

type EventListener = (e: ServerEvent) => void;
type StatusListener = (connected: boolean) => void;

const MIN_BACKOFF_MS = 500;
const MAX_BACKOFF_MS = 5000;
const HEARTBEAT_MS = 25_000;
const OUTBOX_LIMIT = 200;

/** Where an outboxed message goes: dropped, replacing an earlier message with the same key, or appended once. */
function outboxPolicy(msg: ClientMessage): { action: 'drop' } | { action: 'replace' | 'once'; key: string } | null {
  switch (msg.type) {
    case 'ping':
    case 'browser_input':
      return { action: 'drop' };
    case 'terminal_resize':
      return { action: 'replace', key: `terminal_resize:${msg.terminalId}` };
    case 'browser_watch':
      return { action: 'replace', key: `browser_watch:${msg.sessionId}` };
    case 'subscribe':
    case 'abort':
    case 'force_stop':
      return { action: 'once', key: `${msg.type}:${msg.sessionId}` };
    default:
      return null;
  }
}

function outboxKey(msg: ClientMessage): string | null {
  const policy = outboxPolicy(msg);
  return policy && policy.action !== 'drop' ? policy.key : null;
}

class SocketClient {
  private ws: WebSocket | null = null;
  private readonly eventListeners = new Set<EventListener>();
  private readonly statusListeners = new Set<StatusListener>();
  private outbox: ClientMessage[] = [];
  private backoff = MIN_BACKOFF_MS;
  private reconnectTimer: ReturnType<typeof setTimeout> | null = null;
  private heartbeatTimer: ReturnType<typeof setInterval> | null = null;
  /** Time the last heartbeat ping went out without any server frame since */
  private pingPendingSince: number | null = null;
  private started = false;
  private connected = false;
  /** When the connection was lost (or the first connection attempt began); null while connected */
  private disconnectedAt: number | null = Date.now();

  connect(): void {
    if (typeof window === 'undefined' || typeof WebSocket === 'undefined') return;
    if (!this.started) {
      this.started = true;
      window.addEventListener('online', this.reconnectNow);
      document.addEventListener('visibilitychange', () => {
        if (document.visibilityState === 'visible') this.reconnectNow();
      });
    }
    if (!this.ws) this.open();
  }

  send(msg: ClientMessage): void {
    const ws = this.ws;
    if (ws && ws.readyState === WebSocket.OPEN) {
      try {
        ws.send(JSON.stringify(msg));
        return;
      } catch {
        // fall through to the outbox; the close handler will reconnect
      }
    }
    const policy = outboxPolicy(msg);
    if (policy?.action === 'drop') return;
    if (policy) {
      const idx = this.outbox.findIndex((m) => outboxKey(m) === policy.key);
      if (idx >= 0) {
        if (policy.action === 'once') return;
        this.outbox.splice(idx, 1);
      }
    }
    this.outbox.push(msg);
    if (this.outbox.length > OUTBOX_LIMIT) this.outbox.splice(0, this.outbox.length - OUTBOX_LIMIT);
  }

  /** Reconnect immediately (resets the backoff); no-op while connected or while a connection attempt is pending. */
  retryNow(): void {
    this.reconnectNow();
  }

  /** Epoch ms since when the socket has been disconnected; null while connected. */
  disconnectedSince(): number | null {
    return this.connected ? null : this.disconnectedAt;
  }

  onEvent(cb: EventListener): () => void {
    this.eventListeners.add(cb);
    return () => {
      this.eventListeners.delete(cb);
    };
  }

  onStatus(cb: StatusListener): () => void {
    this.statusListeners.add(cb);
    return () => {
      this.statusListeners.delete(cb);
    };
  }

  isConnected(): boolean {
    return this.connected;
  }

  private url(): string {
    const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
    return `${proto}//${window.location.host}/ws`;
  }

  private readonly reconnectNow = () => {
    if (!this.started || this.connected) return;
    if (this.ws && this.ws.readyState === WebSocket.CONNECTING) return;
    this.backoff = MIN_BACKOFF_MS;
    this.clearReconnectTimer();
    this.dropSocket();
    this.open();
  };

  private open(): void {
    this.clearReconnectTimer();
    let ws: WebSocket;
    try {
      ws = new WebSocket(this.url());
    } catch {
      this.scheduleReconnect();
      return;
    }
    this.ws = ws;

    ws.onopen = () => {
      if (this.ws !== ws) return;
      this.backoff = MIN_BACKOFF_MS;
      this.pingPendingSince = null;
      this.startHeartbeat();
      this.setConnected(true);
      this.flushOutbox();
    };
    ws.onmessage = (ev: MessageEvent) => {
      if (this.ws !== ws) return;
      this.pingPendingSince = null;
      if (typeof ev.data !== 'string') return;
      let parsed: unknown;
      try {
        parsed = JSON.parse(ev.data);
      } catch {
        return;
      }
      if (!parsed || typeof parsed !== 'object' || typeof (parsed as { type?: unknown }).type !== 'string') return;
      const event = parsed as ServerEvent;
      for (const cb of [...this.eventListeners]) {
        try {
          cb(event);
        } catch (err) {
          console.error('[LocalClaude] WebSocket event handler failed', err);
        }
      }
    };
    ws.onclose = () => {
      if (this.ws !== ws) return;
      this.ws = null;
      this.stopHeartbeat();
      this.setConnected(false);
      this.scheduleReconnect();
    };
    ws.onerror = () => {
      // `close` always follows `error`; reconnection is handled there.
    };
  }

  /** Detach and close the current socket without waiting for a close handshake. */
  private dropSocket(): void {
    const ws = this.ws;
    if (!ws) return;
    this.ws = null;
    ws.onopen = null;
    ws.onmessage = null;
    ws.onclose = null;
    ws.onerror = null;
    try {
      ws.close();
    } catch {
      // ignore
    }
    this.stopHeartbeat();
    this.setConnected(false);
  }

  private flushOutbox(): void {
    const pending = this.outbox;
    this.outbox = [];
    for (const msg of pending) this.send(msg);
  }

  private scheduleReconnect(): void {
    if (this.reconnectTimer) return;
    const delay = this.backoff;
    this.backoff = Math.min(MAX_BACKOFF_MS, this.backoff * 2);
    this.reconnectTimer = setTimeout(() => {
      this.reconnectTimer = null;
      if (!this.ws) this.open();
    }, delay);
  }

  private clearReconnectTimer(): void {
    if (this.reconnectTimer) {
      clearTimeout(this.reconnectTimer);
      this.reconnectTimer = null;
    }
  }

  private startHeartbeat(): void {
    this.stopHeartbeat();
    this.heartbeatTimer = setInterval(() => {
      const ws = this.ws;
      if (!ws || ws.readyState !== WebSocket.OPEN) return;
      if (this.pingPendingSince !== null) {
        // No frame at all since the previous ping: the connection is dead (e.g. laptop resumed from sleep).
        this.dropSocket();
        this.scheduleReconnect();
        return;
      }
      this.pingPendingSince = Date.now();
      this.send({ type: 'ping' });
    }, HEARTBEAT_MS);
  }

  private stopHeartbeat(): void {
    if (this.heartbeatTimer) {
      clearInterval(this.heartbeatTimer);
      this.heartbeatTimer = null;
    }
    this.pingPendingSince = null;
  }

  private setConnected(value: boolean): void {
    if (this.connected === value) return;
    this.connected = value;
    this.disconnectedAt = value ? null : Date.now();
    for (const cb of [...this.statusListeners]) {
      try {
        cb(value);
      } catch (err) {
        console.error('[LocalClaude] WebSocket status handler failed', err);
      }
    }
  }
}

const client = new SocketClient();

export const socket: {
  connect(): void;
  send(msg: ClientMessage): void;
  onEvent(cb: (e: ServerEvent) => void): () => void;
  onStatus(cb: (connected: boolean) => void): () => void;
  isConnected(): boolean;
  /** Reconnect now instead of waiting for the backoff timer */
  retryNow(): void;
  /** Epoch ms since the socket has been disconnected; null while connected */
  disconnectedSince(): number | null;
} = {
  connect: () => client.connect(),
  send: (msg) => client.send(msg),
  onEvent: (cb) => client.onEvent(cb),
  onStatus: (cb) => client.onStatus(cb),
  isConnected: () => client.isConnected(),
  retryNow: () => client.retryNow(),
  disconnectedSince: () => client.disconnectedSince(),
};
