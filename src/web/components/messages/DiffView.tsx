import { Fragment, memo, useMemo, useState, type ReactNode } from 'react';
import { FileDiff } from 'lucide-react';
import { diffWordsWithSpace } from 'diff';
import { clsx } from 'clsx';
import { pairChangedRows, parseUnifiedDiff, type DiffRow } from './diffParse';

export interface DiffViewProps {
  /** Unified diff text */
  diff: string;
  /** Shows a header with the path and +/− counts when given */
  path?: string;
  /** Max height of the scrollable body in px (default 420) */
  maxHeight?: number;
}

const ROW_LIMIT = 400;
const WORD_DIFF_MAX_LINE = 400;

interface RenderRow extends DiffRow {
  segments: ReactNode[] | null;
}

/** Intra-line highlighting for a removed/added line pair; null when the lines are too different to be useful. */
function wordSegments(oldText: string, newText: string): { del: ReactNode[]; add: ReactNode[] } | null {
  if (oldText.length > WORD_DIFF_MAX_LINE || newText.length > WORD_DIFF_MAX_LINE) return null;
  const changes = diffWordsWithSpace(oldText, newText);
  let common = 0;
  for (const c of changes) if (!c.added && !c.removed) common += c.value.length;
  const longest = Math.max(oldText.length, newText.length, 1);
  if (common / longest < 0.35) return null;
  const del: ReactNode[] = [];
  const add: ReactNode[] = [];
  changes.forEach((c, i) => {
    if (c.added) {
      add.push(
        <span key={i} className="lc-diff-word">
          {c.value}
        </span>,
      );
    } else if (c.removed) {
      del.push(
        <span key={i} className="lc-diff-word">
          {c.value}
        </span>,
      );
    } else {
      del.push(<Fragment key={i}>{c.value}</Fragment>);
      add.push(<Fragment key={i}>{c.value}</Fragment>);
    }
  });
  return { del, add };
}

export const DiffView = memo(function DiffView({ diff, path, maxHeight = 420 }: DiffViewProps) {
  const [showAll, setShowAll] = useState(false);

  const parsed = useMemo(() => {
    const p = parseUnifiedDiff(diff);
    const hunks = p.hunks.map((h) => {
      const pairs = pairChangedRows(h.rows);
      const rows: RenderRow[] = h.rows.map((r) => ({ ...r, segments: null }));
      pairs.forEach((partner, idx) => {
        if (rows[idx].type !== 'del') return;
        const seg = wordSegments(rows[idx].text, rows[partner].text);
        if (seg) {
          rows[idx].segments = seg.del;
          rows[partner].segments = seg.add;
        }
      });
      return { ...h, rows };
    });
    const totalRows = hunks.reduce((n, h) => n + h.rows.length, 0);
    return { hunks, added: p.added, removed: p.removed, totalRows };
  }, [diff]);

  let budget = showAll ? Number.POSITIVE_INFINITY : ROW_LIMIT;
  const truncated = !showAll && parsed.totalRows > ROW_LIMIT;

  return (
    <div className="lc-diff">
      {path && (
        <div className="lc-diff-header">
          <FileDiff size={14} aria-hidden="true" />
          <span className="lc-diff-path" title={path}>
            {path}
          </span>
          <span className="lc-diff-stat">
            <span className="lc-add">+{parsed.added}</span>
            <span className="lc-del">−{parsed.removed}</span>
          </span>
        </div>
      )}
      {parsed.hunks.length === 0 ? (
        <div className="lc-diff-empty">No changes</div>
      ) : (
        <div className="lc-diff-scroll" style={{ maxHeight }}>
          <table className="lc-diff-table">
            <tbody>
              {parsed.hunks.map((h, hi) => {
                if (budget <= 0) return null;
                const rows = h.rows.slice(0, budget);
                budget -= rows.length;
                const showSeparator = hi > 0 || h.oldStart > 1 || h.newStart > 1;
                return (
                  <Fragment key={hi}>
                    {showSeparator && (
                      <tr className="lc-diff-hunk">
                        <td className="lc-diff-num" aria-hidden="true">
                          ⋯
                        </td>
                        <td className="lc-diff-num lc-diff-num-new" aria-hidden="true" />
                        <td className="lc-diff-hunk-text" colSpan={2}>
                          @@ -{h.oldStart},{h.oldLines} +{h.newStart},{h.newLines} @@{h.section ? ` ${h.section}` : ''}
                        </td>
                      </tr>
                    )}
                    {rows.map((r, ri) => (
                      <tr key={ri} className={clsx('lc-diff-row', `is-${r.type}`)}>
                        <td className="lc-diff-num">{r.oldLine ?? ''}</td>
                        <td className="lc-diff-num lc-diff-num-new">{r.newLine ?? ''}</td>
                        <td className="lc-diff-sign" aria-hidden="true">
                          {r.type === 'add' ? '+' : r.type === 'del' ? '−' : ''}
                        </td>
                        <td className="lc-diff-code">{r.type === 'meta' ? r.text : (r.segments ?? r.text)}</td>
                      </tr>
                    ))}
                  </Fragment>
                );
              })}
            </tbody>
          </table>
        </div>
      )}
      {truncated && (
        <button type="button" className="lc-show-all" onClick={() => setShowAll(true)}>
          Show all {parsed.totalRows} lines
        </button>
      )}
    </div>
  );
});
