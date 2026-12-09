import { memo, useCallback, useEffect, useMemo, useState } from 'react';
import { clsx } from 'clsx';
import { RotateCw, Trash2 } from 'lucide-react';
import type { ReinforceRunSummary } from '../../../shared/protocol';
import { formatRelativeTime } from '../../lib/format';
import { useApp } from '../../state/store';
import { useReinforce } from '../../state/reinforceStore';
import { ConfirmModal } from './ConfirmModal';
import { useNow } from './hooks';
import { StatusDot } from './parts';
import { groupRunsByDate, phaseLabel, statusLabel, summaryFigures } from './reinforceLogic';

/** Sidebar content of the Reinforce section: every run like a chat session (title, status dot, last activity). */
export default function ReinforceSidebarList() {
  const summaries = useReinforce((s) => s.summaries);
  const listLoaded = useReinforce((s) => s.listLoaded);
  const listError = useReinforce((s) => s.listError);
  const selectedRunId = useReinforce((s) => s.selectedRunId);
  const inSection = useApp((s) => s.section === 'reinforce');
  const now = useNow(60_000);
  const [pendingDelete, setPendingDelete] = useState<ReinforceRunSummary | null>(null);

  useEffect(() => {
    void useReinforce.getState().init();
  }, []);

  const groups = useMemo(() => groupRunsByDate(summaries, now), [summaries, now]);

  const onSelect = useCallback((id: string) => {
    const app = useApp.getState();
    if (app.section !== 'reinforce') app.setSection('reinforce');
    useReinforce.getState().selectRun(id);
    if (typeof window !== 'undefined' && window.innerWidth < 900 && !app.ui.sidebarCollapsed) app.toggleSidebar();
  }, []);

  const onRequestDelete = useCallback((summary: ReinforceRunSummary) => setPendingDelete(summary), []);

  return (
    <>
      <nav className="lc-rf-side" aria-label="Reinforce runs">
        {!listLoaded ? (
          <div className="lc-rf-side-empty">Loading runs…</div>
        ) : listError && summaries.length === 0 ? (
          <div className="lc-rf-side-empty is-error">
            <span>{listError}</span>
            <button type="button" className="lc-rf-link" onClick={() => void useReinforce.getState().refresh()}>
              <RotateCw size={11} aria-hidden="true" /> Retry
            </button>
          </div>
        ) : groups.length === 0 ? (
          <div className="lc-rf-side-empty">Describe a run on the Reinforce home. Its chat shows up here.</div>
        ) : (
          groups.map((group) => (
            <section key={group.label} className="lc-rf-side-group">
              <div className="lc-rf-side-label">{group.label}</div>
              <ul>
                {group.items.map((item) => (
                  <RunRow
                    key={item.id}
                    summary={item}
                    active={inSection && item.id === selectedRunId}
                    now={now}
                    onSelect={onSelect}
                    onRequestDelete={onRequestDelete}
                  />
                ))}
              </ul>
            </section>
          ))
        )}
      </nav>
      <ConfirmModal
        open={!!pendingDelete}
        title="Delete run?"
        message={
          pendingDelete ? (
            <>
              <strong>{pendingDelete.title || 'Untitled run'}</strong>, its conversation and its history will be
              permanently deleted. Files in the project folder stay. This can&apos;t be undone.
            </>
          ) : null
        }
        confirmLabel="Delete"
        danger
        onCancel={() => setPendingDelete(null)}
        onConfirm={async () => {
          if (!pendingDelete) return;
          const id = pendingDelete.id;
          setPendingDelete(null);
          await useReinforce.getState().deleteRun(id);
        }}
      />
    </>
  );
}

interface RunRowProps {
  summary: ReinforceRunSummary;
  active: boolean;
  now: number;
  onSelect: (id: string) => void;
  onRequestDelete: (summary: ReinforceRunSummary) => void;
}

const RunRow = memo(function RunRow({ summary, active, now, onSelect, onRequestDelete }: RunRowProps) {
  const title = summary.title || 'Untitled run';
  const figures = summaryFigures(summary);
  const kindLabel = figures.kind === 'live' ? 'Live' : 'Goal';
  const state = summary.status === 'running' ? phaseLabel(summary.phase) : statusLabel(summary.status);
  const meta = [kindLabel, state, figures.value !== '—' ? figures.value : null].filter(Boolean).join(' · ');
  const time = formatRelativeTime(summary.updatedAt, now);
  const tooltip = [title, `${kindLabel} run · ${state}`, summary.workspace, `${figures.valueLabel}: ${figures.value}`, `Last activity ${time}`]
    .filter(Boolean)
    .join('\n');

  return (
    <li className={clsx('lc-rf-side-row', active && 'is-active', `is-${summary.status}`)} data-kind={figures.kind}>
      <button
        type="button"
        className="lc-rf-side-main"
        onClick={() => onSelect(summary.id)}
        title={tooltip}
        aria-current={active ? 'page' : undefined}
      >
        <StatusDot status={summary.status} />
        <span className="lc-rf-side-text">
          <span className="lc-rf-side-title">
            <span className="lc-rf-side-title-text">{title}</span>
            <span className="lc-rf-side-time">{time}</span>
          </span>
          <span className={clsx('lc-rf-side-meta', figures.tone && `is-${figures.tone}`)}>{meta}</span>
        </span>
      </button>
      {summary.status !== 'running' && (
        <button
          type="button"
          className="lc-rf-icon-btn lc-rf-side-delete"
          onClick={() => onRequestDelete(summary)}
          aria-label={`Delete ${title}`}
          title="Delete run"
        >
          <Trash2 size={13} aria-hidden="true" />
        </button>
      )}
    </li>
  );
});
