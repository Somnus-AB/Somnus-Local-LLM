/**
 * "What it currently believes matters" (SPEC-PHASE3.md §12.2): the signal summary a policy version reports and the
 * plain-language diff between consecutive versions. Thin view helpers over the shared reinforceSignals module; no
 * React / DOM dependencies.
 */
import type { LivePolicyVersion, SignalSummaryEntry } from '../../../../shared/reinforce';
import { describeSignalDiff, formatSignalWeight, normalizeSignalSummary } from '../../../../shared/reinforceSignals';

/** Entries of a version's signal summary that are well-formed, in the builder's order of importance ([] when none). */
export function summaryEntries(summary: SignalSummaryEntry[] | null | undefined): SignalSummaryEntry[] {
  return Array.isArray(summary) ? (normalizeSignalSummary(summary) ?? []) : [];
}

/** "×0.6" / "" */
export function signalWeightLabel(weight: number | null): string {
  const text = formatSignalWeight(weight);
  return text ? `×${text}` : '';
}

export interface VersionChange {
  /** The version this one is compared with (the previous version number) */
  fromVersion: number;
  /** Plain sentences from describeSignalDiff; [] when nothing changed or nothing is known */
  lines: string[];
  /** false when neither version reported a signal summary (nothing to compare) */
  known: boolean;
  /** true when both versions reported a summary and they are the same */
  same: boolean;
}

/** The previous version (next-lower number) of `v`, if any. */
export function previousVersion(versions: readonly LivePolicyVersion[], v: LivePolicyVersion): LivePolicyVersion | null {
  let prev: LivePolicyVersion | null = null;
  for (const x of versions) {
    if (x.version < v.version && (!prev || x.version > prev.version)) prev = x;
  }
  return prev;
}

/**
 * "What changed" between a version and its predecessor (§12.2), computed from the two signal summaries — shown for
 * rejected versions too, so a regression is explained, not just scored. Null for the first version.
 */
export function versionChange(versions: readonly LivePolicyVersion[], v: LivePolicyVersion): VersionChange | null {
  const prev = previousVersion(versions, v);
  if (!prev) return null;
  const a = summaryEntries(prev.signalSummary);
  const b = summaryEntries(v.signalSummary);
  if (a.length === 0 && b.length === 0) return { fromVersion: prev.version, lines: [], known: false, same: false };
  const lines = describeSignalDiff(a.length > 0 ? a : null, b.length > 0 ? b : null).filter((line) => typeof line === 'string' && line.trim() !== '');
  return { fromVersion: prev.version, lines, known: true, same: a.length > 0 && b.length > 0 && lines.length === 0 };
}
