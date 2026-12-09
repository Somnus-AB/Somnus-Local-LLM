/**
 * Pure helpers for the run operator agent (SPEC-PHASE3.md §11.1 / §11.4): which messages of the hidden operator session
 * belong to an `operator_turn` thread entry, whether a turn is running, and the capped, immutable event reducer of the
 * operator session store. No React / DOM dependencies.
 */
import type { AssistantMessage, ChatMessage, ReinforceRun, ServerEvent, Session, ToolResultMessage } from '../../../../shared/protocol';
import type { RunThreadEntry } from '../../../../shared/reinforceThread';
import { applySessionEvent, sessionEventTarget } from '../reinforceLogic';

export type OperatorTurnEntry = Extract<RunThreadEntry, { kind: 'operator_turn' }>;

export interface OperatorTurnSlice {
  /** The turn's user message is (still) in the loaded session */
  found: boolean;
  /** The operator's messages of this turn: after its user message, up to the next user message */
  messages: ChatMessage[];
}

const NOT_FOUND: OperatorTurnSlice = { found: false, messages: [] };

/** Messages of one operator turn. The user message itself (text + run brief) is never included. */
export function sliceOperatorTurn(messages: readonly ChatMessage[], userMessageId: string): OperatorTurnSlice {
  let start = -1;
  for (let i = messages.length - 1; i >= 0; i--) {
    if (messages[i].id === userMessageId) {
      start = i;
      break;
    }
  }
  if (start < 0) return NOT_FOUND;
  let end = messages.length;
  for (let i = start + 1; i < messages.length; i++) {
    if (messages[i].role === 'user') {
      end = i;
      break;
    }
  }
  return { found: true, messages: messages.slice(start + 1, end) };
}

/** Per-turn groups for every operator_turn entry, keyed by entry id. */
export function groupOperatorTurns(
  messages: readonly ChatMessage[],
  entries: readonly OperatorTurnEntry[],
): Map<string, OperatorTurnSlice> {
  const out = new Map<string, OperatorTurnSlice>();
  for (const entry of entries) out.set(entry.id, sliceOperatorTurn(messages, entry.userMessageId));
  return out;
}

/** The operator turn that is running right now (the newest running `operator_turn` entry), or null. */
export function activeOperatorTurn(run: ReinforceRun): OperatorTurnEntry | null {
  const thread = Array.isArray(run.thread) ? run.thread : [];
  for (let i = thread.length - 1; i >= 0; i--) {
    const e = thread[i];
    if (e && e.kind === 'operator_turn') return e.status === 'running' ? e : null;
  }
  return null;
}

// ───────────────────────────── capped event reducer ─────────────────────────────

/** Operator session messages kept in memory (oldest dropped first). */
export const OPERATOR_MESSAGE_CAP = 600;
/** Characters kept per assistant text / thinking / tool result (streaming stops growing past it). */
export const OPERATOR_TEXT_CAP = 200_000;

export const TRUNCATED_MARK = '\n\n… (truncated)';

function capText(text: string, cap: number): string {
  return text.length > cap ? text.slice(0, cap) + TRUNCATED_MARK : text;
}

function capMessage(message: ChatMessage, cap: number): ChatMessage {
  if (message.role === 'assistant') {
    if (message.content.length <= cap && message.thinking.length <= cap) return message;
    const m: AssistantMessage = { ...message, content: capText(message.content, cap), thinking: capText(message.thinking, cap) };
    return m;
  }
  if (message.role === 'tool') {
    if (message.content.length <= cap) return message;
    const m: ToolResultMessage = { ...message, content: capText(message.content, cap) };
    return m;
  }
  return message;
}

export interface OperatorCaps {
  messages: number;
  text: number;
}

const DEFAULT_CAPS: OperatorCaps = { messages: OPERATOR_MESSAGE_CAP, text: OPERATOR_TEXT_CAP };

/**
 * Applies a WebSocket event to the loaded operator session: deltas are appended immutably, full updates replace the
 * message, and the result is capped (message count and text length). Events of other sessions — and deltas that would
 * grow a message past the text cap — return the same object.
 */
export function applyOperatorEvent(session: Session, e: ServerEvent, caps: OperatorCaps = DEFAULT_CAPS): Session {
  if (sessionEventTarget(e) !== session.id) return session;
  if (e.type === 'message_delta') {
    const msg = findMessage(session.messages, e.messageId);
    if (msg?.role === 'assistant' && msg.content.length + msg.thinking.length >= caps.text) return session;
  }
  const next = applySessionEvent(session, e);
  if (next === session) return session;
  if (e.type === 'todos_updated' || e.type === 'usage') return next;

  let messages = next.messages;
  if (e.type === 'message_added' || e.type === 'message_updated' || e.type === 'message_delta') {
    const id = e.type === 'message_delta' ? e.messageId : e.message.id;
    const idx = lastIndexOf(messages, id);
    if (idx >= 0) {
      const capped = capMessage(messages[idx], caps.text);
      if (capped !== messages[idx]) {
        messages = messages.slice();
        messages[idx] = capped;
      }
    }
  } else {
    messages = messages.map((m) => capMessage(m, caps.text));
  }
  if (messages.length > caps.messages) messages = messages.slice(messages.length - caps.messages);
  return messages === next.messages ? next : { ...next, messages };
}

/** A freshly loaded session, capped like live events. */
export function capOperatorSession(session: Session, caps: OperatorCaps = DEFAULT_CAPS): Session {
  let messages = session.messages.map((m) => capMessage(m, caps.text));
  if (messages.length > caps.messages) messages = messages.slice(messages.length - caps.messages);
  const same = messages.length === session.messages.length && messages.every((m, i) => m === session.messages[i]);
  return same ? session : { ...session, messages };
}

function lastIndexOf(messages: readonly ChatMessage[], id: string): number {
  for (let i = messages.length - 1; i >= 0; i--) if (messages[i].id === id) return i;
  return -1;
}

function findMessage(messages: readonly ChatMessage[], id: string): ChatMessage | undefined {
  const idx = lastIndexOf(messages, id);
  return idx >= 0 ? messages[idx] : undefined;
}

/** Short status of a finished turn for its footer chip; null when it simply finished. */
export function operatorTurnOutcome(status: OperatorTurnEntry['status']): { label: string; tone: 'danger' | 'warning' } | null {
  if (status === 'error') return { label: 'Error', tone: 'danger' };
  if (status === 'aborted') return { label: 'Stopped', tone: 'warning' };
  return null;
}
