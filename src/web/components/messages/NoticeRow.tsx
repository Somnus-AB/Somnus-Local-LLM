import { memo } from 'react';
import { CircleAlert, Info, TriangleAlert } from 'lucide-react';
import { clsx } from 'clsx';
import type { NoticeMessage } from '../../../shared/protocol';

/** UI-only notice (context compacted, step limit reached, Ollama errors…). */
export const NoticeRow = memo(function NoticeRow({ notice }: { notice: NoticeMessage }) {
  const Icon = notice.level === 'error' ? CircleAlert : notice.level === 'warning' ? TriangleAlert : Info;
  return (
    <div className={clsx('lc-notice', `is-${notice.level}`)} role={notice.level === 'error' ? 'alert' : 'note'}>
      <Icon size={14} aria-hidden="true" />
      <span className="lc-notice-text">{notice.content}</span>
    </div>
  );
});
