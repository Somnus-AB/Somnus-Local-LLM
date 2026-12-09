import { memo, useState } from 'react';
import { ChevronRight, ScrollText } from 'lucide-react';
import { clsx } from 'clsx';
import type { SummaryMessage } from '../../../shared/protocol';
import { Markdown } from './Markdown';

/** Collapsible "Conversation summary" row that replaces compacted history. */
export const SummaryRow = memo(function SummaryRow({ summary }: { summary: SummaryMessage }) {
  const [open, setOpen] = useState(false);
  const n = summary.replacedCount;
  return (
    <div className={clsx('lc-summary', open && 'is-open')}>
      <button
        type="button"
        className="lc-summary-header"
        onClick={() => setOpen((v) => !v)}
        aria-expanded={open}
        title={open ? 'Hide summary' : 'Show summary'}
      >
        <ScrollText size={14} aria-hidden="true" />
        <span className="lc-summary-title">Conversation summary</span>
        {n > 0 && (
          <span className="lc-summary-meta">
            · {n} earlier {n === 1 ? 'message' : 'messages'}
          </span>
        )}
        <span className="lc-summary-spacer" />
        <ChevronRight size={14} className="lc-summary-chevron" aria-hidden="true" />
      </button>
      {open && (
        <div className="lc-summary-body">
          <Markdown content={summary.content} />
        </div>
      )}
    </div>
  );
});
