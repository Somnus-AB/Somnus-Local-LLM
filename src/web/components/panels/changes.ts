/**
 * Derives the "Changes" panel data from a session's tool results (pure; unit-tested).
 */
import type { ChatMessage, ToolResultMessage } from '../../../shared/protocol';

export interface FileEdit {
  /** tool result message id */
  id: string;
  toolCallId: string;
  toolName: string;
  createdAt: number;
  diff: string;
  added: number;
  removed: number;
  created: boolean;
}

export interface FileChange {
  /** normalized grouping key */
  key: string;
  /** display path (as reported by the most recent edit) */
  path: string;
  added: number;
  removed: number;
  /** the first recorded edit created the file */
  created: boolean;
  edits: FileEdit[];
  firstChangedAt: number;
  lastChangedAt: number;
}

export interface ChangesSummary {
  files: FileChange[];
  added: number;
  removed: number;
  editCount: number;
}

export const EMPTY_CHANGES: ChangesSummary = Object.freeze({
  files: [],
  added: 0,
  removed: 0,
  editCount: 0,
}) as ChangesSummary;

/** Forward slashes, no leading "./", no trailing slash; lower-cased when the filesystem is case-insensitive. */
export function normalizeChangePath(p: string, caseInsensitive: boolean): string {
  let s = p.trim().replace(/\\/g, '/');
  while (s.startsWith('./')) s = s.slice(2);
  s = s.replace(/\/{2,}/g, '/');
  if (s.length > 1 && s.endsWith('/')) s = s.slice(0, -1);
  return caseInsensitive ? s.toLowerCase() : s;
}

function isDiffResult(m: ChatMessage): m is ToolResultMessage & { display: { kind: 'diff' } } {
  return m.role === 'tool' && m.status === 'ok' && m.display != null && m.display.kind === 'diff';
}

/** Groups successful diff-producing tool results by file, in order of first change. */
export function deriveChanges(messages: ChatMessage[], opts: { caseInsensitive?: boolean } = {}): ChangesSummary {
  const caseInsensitive = opts.caseInsensitive ?? false;
  const byKey = new Map<string, FileChange>();
  let added = 0;
  let removed = 0;
  let editCount = 0;

  for (const m of messages) {
    if (!isDiffResult(m)) continue;
    const d = m.display;
    if (d.kind !== 'diff') continue;
    const key = normalizeChangePath(d.path, caseInsensitive);
    const edit: FileEdit = {
      id: m.id,
      toolCallId: m.toolCallId,
      toolName: m.toolName,
      createdAt: m.createdAt,
      diff: d.diff,
      added: Number.isFinite(d.added) ? d.added : 0,
      removed: Number.isFinite(d.removed) ? d.removed : 0,
      created: !!d.created,
    };
    let group = byKey.get(key);
    if (!group) {
      group = {
        key,
        path: d.path,
        added: 0,
        removed: 0,
        created: edit.created,
        edits: [],
        firstChangedAt: m.createdAt,
        lastChangedAt: m.createdAt,
      };
      byKey.set(key, group);
    }
    group.path = d.path;
    group.edits.push(edit);
    group.added += edit.added;
    group.removed += edit.removed;
    group.lastChangedAt = Math.max(group.lastChangedAt, m.createdAt);
    added += edit.added;
    removed += edit.removed;
    editCount++;
  }

  if (editCount === 0) return EMPTY_CHANGES;
  return { files: [...byKey.values()], added, removed, editCount };
}

/** Case-insensitive grouping on Windows hosts. */
export function hostIsCaseInsensitive(): boolean {
  if (typeof window === 'undefined') return false;
  const desktop = window.localClaudeDesktop?.platform;
  if (desktop) return desktop === 'win32' || desktop === 'darwin';
  const nav = typeof navigator !== 'undefined' ? navigator : null;
  const platform = (nav as (Navigator & { userAgentData?: { platform?: string } }) | null)?.userAgentData?.platform
    ?? nav?.platform
    ?? nav?.userAgent
    ?? '';
  return /win|mac/i.test(platform);
}
