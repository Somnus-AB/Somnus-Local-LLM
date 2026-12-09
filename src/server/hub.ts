import { WebSocket } from 'ws';
import type { ServerEvent } from '../shared/protocol';

/** Something events can be broadcast to (the Hub, or a fake in tests). */
export interface EventSink {
  broadcast(event: ServerEvent): void;
}

/** A client that falls this far behind (e.g. a frozen tab) is disconnected instead of buffering forever. */
const MAX_BUFFERED_BYTES = 64 * 1024 * 1024;

/**
 * WebSocket connection set + broadcast (SPEC.md §5.3). Events go to all clients, except targeted sends
 * ({@link Hub.broadcastTo}, e.g. browser screencast frames only to the clients watching that session).
 * Every connection gets a stable client id ("c1", "c2", …) used for per-connection state such as browser watchers.
 */
export class Hub implements EventSink {
  private readonly clients = new Set<WebSocket>();
  private readonly alive = new WeakMap<WebSocket, boolean>();
  private readonly ids = new WeakMap<WebSocket, string>();
  private readonly listeners = new Set<(event: ServerEvent) => void>();
  private readonly disconnectListeners = new Set<(clientId: string) => void>();
  private nextClientId = 0;
  private heartbeat: NodeJS.Timeout | null = null;

  get size(): number {
    return this.clients.size;
  }

  /** Registers a connection and returns its client id. Disconnect listeners run once when the socket closes. */
  add(ws: WebSocket): string {
    const existing = this.ids.get(ws);
    if (existing) {
      this.clients.add(ws);
      return existing;
    }
    const id = `c${++this.nextClientId}`;
    this.ids.set(ws, id);
    this.clients.add(ws);
    this.alive.set(ws, true);
    ws.on('pong', () => this.alive.set(ws, true));
    ws.once('close', () => {
      this.clients.delete(ws);
      for (const listener of [...this.disconnectListeners]) {
        try {
          listener(id);
        } catch (err) {
          console.error('[localclaude] disconnect listener failed:', err);
        }
      }
    });
    return id;
  }

  remove(ws: WebSocket): void {
    this.clients.delete(ws);
  }

  /** Client id of a connection registered with {@link add}. */
  clientId(ws: WebSocket): string | undefined {
    return this.ids.get(ws);
  }

  /** In-process observers of every broadcast event (used by tests and diagnostics). */
  onEvent(listener: (event: ServerEvent) => void): () => void {
    this.listeners.add(listener);
    return () => this.listeners.delete(listener);
  }

  /** Called with the client id when a connection closes (also for connections dropped by the heartbeat). */
  onDisconnect(listener: (clientId: string) => void): () => void {
    this.disconnectListeners.add(listener);
    return () => this.disconnectListeners.delete(listener);
  }

  /** Sends one event to one client. */
  send(ws: WebSocket, event: ServerEvent): boolean {
    let data: string;
    try {
      data = JSON.stringify(event);
    } catch (err) {
      console.error('[localclaude] could not serialize event', event.type, err);
      return false;
    }
    return this.sendRaw(ws, data);
  }

  broadcast(event: ServerEvent): void {
    for (const listener of this.listeners) {
      try {
        listener(event);
      } catch (err) {
        console.error('[localclaude] event listener failed:', err);
      }
    }
    if (this.clients.size === 0) return;
    let data: string;
    try {
      data = JSON.stringify(event);
    } catch (err) {
      console.error('[localclaude] could not serialize event', event.type, err);
      return;
    }
    for (const ws of this.clients) this.sendRaw(ws, data);
  }

  /**
   * Sends an event only to the clients whose id passes `filter` (serialized once, only when at least one matches).
   * In-process `onEvent` listeners are not called — targeted events are per-connection traffic, not state changes.
   * Returns the number of clients it was sent to.
   */
  broadcastTo(filter: (clientId: string) => boolean, event: ServerEvent): number {
    let data: string | null = null;
    let sent = 0;
    for (const ws of this.clients) {
      const id = this.ids.get(ws);
      if (!id || !filter(id)) continue;
      if (data === null) {
        try {
          data = JSON.stringify(event);
        } catch (err) {
          console.error('[localclaude] could not serialize event', event.type, err);
          return 0;
        }
      }
      if (this.sendRaw(ws, data)) sent++;
    }
    return sent;
  }

  private sendRaw(ws: WebSocket, data: string): boolean {
    if (ws.readyState !== WebSocket.OPEN) return false;
    if (ws.bufferedAmount > MAX_BUFFERED_BYTES) {
      this.clients.delete(ws);
      ws.terminate();
      return false;
    }
    ws.send(data, (err) => {
      if (err) this.clients.delete(ws);
    });
    return true;
  }

  /** Pings clients periodically and drops the ones that stopped answering (sleeping laptops, killed tabs). */
  startHeartbeat(intervalMs = 30000): void {
    this.stopHeartbeat();
    this.heartbeat = setInterval(() => {
      for (const ws of this.clients) {
        if (this.alive.get(ws) === false) {
          this.clients.delete(ws);
          ws.terminate();
          continue;
        }
        this.alive.set(ws, false);
        try {
          ws.ping();
        } catch {
          this.clients.delete(ws);
          ws.terminate();
        }
      }
    }, intervalMs);
    this.heartbeat.unref?.();
  }

  stopHeartbeat(): void {
    if (this.heartbeat) clearInterval(this.heartbeat);
    this.heartbeat = null;
  }

  /** Closes every connection (graceful close frame, then terminate stragglers after `timeoutMs`). */
  async closeAll(code = 1001, reason = 'Server shutting down', timeoutMs = 1000): Promise<void> {
    this.stopHeartbeat();
    const sockets = [...this.clients];
    this.clients.clear();
    if (sockets.length === 0) return;
    await Promise.all(
      sockets.map(
        (ws) =>
          new Promise<void>((resolve) => {
            if (ws.readyState === WebSocket.CLOSED) {
              resolve();
              return;
            }
            const timer = setTimeout(() => {
              ws.terminate();
              resolve();
            }, timeoutMs);
            timer.unref?.();
            ws.once('close', () => {
              clearTimeout(timer);
              resolve();
            });
            try {
              ws.close(code, reason);
            } catch {
              ws.terminate();
            }
          }),
      ),
    );
  }
}
