import type {
  AssistantMessage,
  ChatMessage,
  NoticeMessage,
  SummaryMessage,
  ToolResultMessage,
  UserMessage,
} from '../../../shared/protocol';

/**
 * Pure grouping of a session's flat message list into visual rows.
 *
 * - Consecutive assistant / tool messages form one "assistant turn".
 * - Tool results are paired with the assistant tool call that produced them (by toolCallId) and rendered inside the
 *   turn, never as standalone rows. Results whose call can't be found ("orphans") are still shown inside the turn.
 * - user / summary / notice messages are their own rows and close the current turn.
 * - An error notice repeating the error already shown on the preceding assistant message is not shown twice.
 */

export interface AssistantEntry {
  kind: 'assistant';
  message: AssistantMessage;
  /** Aligned with message.toolCalls; null when no result exists (yet) */
  results: (ToolResultMessage | null)[];
}

export interface OrphanResultEntry {
  kind: 'orphan';
  result: ToolResultMessage;
}

export type TurnEntry = AssistantEntry | OrphanResultEntry;

export interface TurnItem {
  kind: 'turn';
  key: string;
  entries: TurnEntry[];
}

export type RenderItem =
  | { kind: 'user'; key: string; message: UserMessage }
  | TurnItem
  | { kind: 'summary'; key: string; message: SummaryMessage }
  | { kind: 'notice'; key: string; message: NoticeMessage };

export function buildRenderItems(messages: readonly ChatMessage[]): RenderItem[] {
  const resultsByCallId = new Map<string, ToolResultMessage>();
  const knownCallIds = new Set<string>();
  for (const m of messages) {
    if (m.role === 'tool') {
      // First result wins if the server ever produced duplicates.
      if (!resultsByCallId.has(m.toolCallId)) resultsByCallId.set(m.toolCallId, m);
    } else if (m.role === 'assistant') {
      for (const c of m.toolCalls) knownCallIds.add(c.id);
    }
  }

  const items: RenderItem[] = [];
  const usedResults = new Set<ToolResultMessage>();
  let turn: TurnItem | null = null;

  for (const m of messages) {
    switch (m.role) {
      case 'user':
        turn = null;
        items.push({ kind: 'user', key: m.id, message: m });
        break;
      case 'assistant': {
        const results = m.toolCalls.map((c) => {
          const r = resultsByCallId.get(c.id);
          if (r && !usedResults.has(r)) {
            usedResults.add(r);
            return r;
          }
          return null;
        });
        if (!turn) {
          turn = { kind: 'turn', key: m.id, entries: [] };
          items.push(turn);
        }
        turn.entries.push({ kind: 'assistant', message: m, results });
        break;
      }
      case 'tool': {
        // Rendered under its call (the call may even come later in corrupt data). Duplicate results for the same
        // call id and results without any call are shown as orphans so nothing silently disappears.
        if (knownCallIds.has(m.toolCallId) && resultsByCallId.get(m.toolCallId) === m) break;
        if (!turn) {
          turn = { kind: 'turn', key: m.id, entries: [] };
          items.push(turn);
        }
        turn.entries.push({ kind: 'orphan', result: m });
        break;
      }
      case 'summary':
        turn = null;
        items.push({ kind: 'summary', key: m.id, message: m });
        break;
      case 'notice': {
        const last: TurnEntry | undefined = turn ? turn.entries[turn.entries.length - 1] : undefined;
        const duplicateError =
          m.level === 'error' &&
          last !== undefined &&
          last.kind === 'assistant' &&
          !!last.message.error &&
          last.message.error.trim() === m.content.trim();
        turn = null;
        if (!duplicateError) items.push({ kind: 'notice', key: m.id, message: m });
        break;
      }
      default:
        break;
    }
  }
  return items;
}

/** Index of the turn that a currently active run is producing, or -1. */
export function liveTurnIndex(items: readonly RenderItem[], running: boolean): number {
  if (!running) return -1;
  for (let i = items.length - 1; i >= 0; i--) {
    const it = items[i];
    if (it.kind === 'turn') return i;
    if (it.kind === 'user') return -1;
  }
  return -1;
}

/** Plain text of all assistant answers in a turn (for the copy button). */
export function turnText(entries: readonly TurnEntry[]): string {
  const parts: string[] = [];
  for (const e of entries) {
    if (e.kind === 'assistant' && e.message.content.trim()) parts.push(e.message.content.trim());
  }
  return parts.join('\n\n');
}

/** Wall time of a turn: model durations + tool durations. */
export function turnDurationMs(entries: readonly TurnEntry[]): number | null {
  let total = 0;
  let any = false;
  for (const e of entries) {
    if (e.kind === 'assistant') {
      if (e.message.durationMs != null) {
        total += e.message.durationMs;
        any = true;
      }
      for (const r of e.results) {
        if (r) {
          total += r.durationMs;
          any = true;
        }
      }
    } else {
      total += e.result.durationMs;
      any = true;
    }
  }
  return any ? total : null;
}

export function sameArray<T>(a: readonly T[], b: readonly T[]): boolean {
  if (a === b) return true;
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
  return true;
}

/** Structural equality of turn entries by message identity (used by React.memo comparators). */
export function sameEntries(a: readonly TurnEntry[], b: readonly TurnEntry[]): boolean {
  if (a === b) return true;
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) {
    const x = a[i];
    const y = b[i];
    if (x.kind !== y.kind) return false;
    if (x.kind === 'assistant' && y.kind === 'assistant') {
      if (x.message !== y.message || !sameArray(x.results, y.results)) return false;
    } else if (x.kind === 'orphan' && y.kind === 'orphan') {
      if (x.result !== y.result) return false;
    }
  }
  return true;
}
