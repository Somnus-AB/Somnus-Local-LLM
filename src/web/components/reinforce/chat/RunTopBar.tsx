import { useRef, useState, type ReactNode } from 'react';
import { clsx } from 'clsx';
import {
  ArrowLeft,
  Copy,
  Ellipsis,
  FilePenLine,
  OctagonX,
  PanelRight,
  PanelRightClose,
  Pause,
  Pencil,
  Play,
  RotateCcw,
  Square,
  Timer,
  Trash2,
} from 'lucide-react';
import type { ReinforceRun } from '../../../../shared/protocol';
import { basename, formatDuration } from '../../../lib/format';
import { useReinforce } from '../../../state/reinforceStore';
import { Popover } from '../../common/Popover';
import { MiniRing } from '../brandParts';
import { useNow } from '../hooks';
import { StatusChip } from '../parts';
import { cloneConfigForRerun, phaseLabel, runKind } from '../reinforceLogic';
import { autopilotOn, autopilotPatch } from './autopilotLogic';
import { AutopilotPill } from './AutopilotPill';
import { RunProjectButton } from './RunProjectButton';
import { applyEdits, chatControls, runElapsedMs } from './threadLogic';

function MenuItem({
  icon,
  label,
  onSelect,
  danger = false,
  disabled = false,
  title,
}: {
  icon: ReactNode;
  label: string;
  onSelect: () => void;
  danger?: boolean;
  disabled?: boolean;
  title?: string;
}) {
  return (
    <button
      type="button"
      role="menuitem"
      className={clsx('lc-menu-item lc-rf-menu-item', danger && 'is-danger')}
      disabled={disabled}
      title={title}
      onClick={onSelect}
    >
      {icon}
      <span>{label}</span>
    </button>
  );
}

/**
 * Run chat top bar: back, title (rename inline), kind chip, status + phase, elapsed, START / PAUSE / RESUME / STOP →
 * FORCE STOP / START AGAIN, RUN ▶ (run the project, §20), the side panel toggle and a menu (rename, edit in full form,
 * duplicate, force stop, delete).
 */
export function RunTopBar({ run, onRequestDelete }: { run: ReinforceRun; onRequestDelete: () => void }) {
  const busy = useReinforce((s) => s.busy[run.id]);
  const request = useReinforce((s) => s.requests[run.id]);
  const panelOpen = useReinforce((s) => s.panel.open);
  const running = run.status === 'running';
  const now = useNow(1000, running || !!request);
  const controls = chatControls(run.status, request, now);
  const kind = runKind(run);
  const elapsed = runElapsedMs(run, now);
  const [renaming, setRenaming] = useState(false);
  const [titleDraft, setTitleDraft] = useState('');
  const [menuOpen, setMenuOpen] = useState(false);
  const menuRef = useRef<HTMLButtonElement>(null);
  const store = useReinforce.getState;
  const title = run.title || 'Untitled run';

  const startRename = () => {
    setMenuOpen(false);
    setTitleDraft(run.title);
    setRenaming(true);
  };

  const commitRename = async (commit: boolean) => {
    if (!renaming) return;
    setRenaming(false);
    const next = titleDraft.replace(/\s+/g, ' ').trim().slice(0, 200);
    if (commit && next && next !== run.title) await store().updateRun(run.id, { title: next });
  };

  const effectiveConfig = () => applyEdits(run.config, store().edits[run.id]);
  const autopilot = autopilotOn(run.config);

  // Hot toggle (§13.2): PATCH {config:{autopilot}} in any status; turning it on also turns YOLO on.
  const toggleAutopilot = (next: boolean) => {
    if (busy) return;
    void store().updateRun(run.id, { config: autopilotPatch(next) });
  };

  const duplicate = () => {
    setMenuOpen(false);
    const copyTitle = run.title ? `${run.title} (copy)` : '';
    if (kind === 'live') store().openLiveWizard({ runId: null, config: effectiveConfig(), title: copyTitle });
    else store().newRun({ config: cloneConfigForRerun(effectiveConfig()), title: copyTitle });
  };

  const editInForm = () => {
    setMenuOpen(false);
    if (kind === 'live') store().openLiveWizard({ runId: run.id, config: effectiveConfig(), title: run.title });
    else store().newRun({ config: effectiveConfig(), title: run.title, editingRunId: run.id });
  };

  return (
    <header className="lc-rf-chat-top" data-kind={kind}>
      <button type="button" className="lc-rf-icon-btn" onClick={() => store().showHome()} aria-label="Reinforce home" title="Reinforce home">
        <ArrowLeft size={15} aria-hidden="true" />
      </button>

      <div className="lc-rf-chat-titlebox">
        {renaming ? (
          <input
            className="lc-rf-input lc-rf-chat-title-input"
            autoFocus
            value={titleDraft}
            maxLength={200}
            aria-label="Run title"
            onChange={(e) => setTitleDraft(e.target.value)}
            onFocus={(e) => e.currentTarget.select()}
            onBlur={() => void commitRename(true)}
            onKeyDown={(e) => {
              if (e.key === 'Enter') {
                e.preventDefault();
                void commitRename(true);
              } else if (e.key === 'Escape') {
                e.preventDefault();
                e.stopPropagation();
                void commitRename(false);
              }
            }}
          />
        ) : (
          <h1 className="lc-rf-chat-title" title={`${title}\nDouble-click to rename`} onDoubleClick={startRename}>
            {title}
          </h1>
        )}
        <div className="lc-rf-chat-sub">
          <span className="lc-rf-kind-tag">{kind === 'live' ? 'Live' : 'Goal'}</span>
          <StatusChip status={run.status} />
          {running && (
            <span className="lc-rf-chat-phase" title={run.phaseDetail ?? undefined}>
              <MiniRing size={12} spinning />
              {phaseLabel(run.phase)}
            </span>
          )}
          {run.status !== 'draft' && (
            <span className="lc-rf-hud" title="Working time">
              <Timer size={11} aria-hidden="true" />
              {elapsed > 0 ? formatDuration(elapsed) : '—'}
            </span>
          )}
          <span className="lc-rf-hud lc-rf-chat-folder" title={run.config.workspace || 'No project folder yet'}>
            {basename(run.config.workspace) || 'No folder'}
          </span>
          <AutopilotPill on={autopilot} busy={busy === 'update'} disabled={!!busy && busy !== 'update'} onToggle={toggleAutopilot} />
          {run.config.yolo && (
            <span className="lc-rf-hud is-danger" title="Every builder action is auto-approved">
              YOLO
            </span>
          )}
          {kind === 'live' && run.config.live?.actionMode === 'live' && (
            <span className="lc-rf-hud is-danger" title="The policy may cause real side effects">
              Live actions
            </span>
          )}
        </div>
      </div>

      <div className="lc-rf-chat-controls">
        {controls.start && (
          <button
            type="button"
            className="lc-rf-btn lc-rf-btn-primary"
            disabled={!!busy}
            onClick={() => void store().startDraft(run.id)}
            title="Save pending settings and start the run"
          >
            <Play size={13} aria-hidden="true" />
            Start
            <span className="lc-rf-arrow" aria-hidden="true" />
          </button>
        )}
        {controls.resume && (
          <button type="button" className="lc-rf-btn lc-rf-btn-primary" disabled={!!busy} onClick={() => void store().runAction(run.id, 'resume')}>
            <Play size={13} aria-hidden="true" />
            Resume
            <span className="lc-rf-arrow" aria-hidden="true" />
          </button>
        )}
        {controls.pause && (
          <button
            type="button"
            className="lc-rf-btn"
            disabled={!!busy || controls.pausing}
            onClick={() => void store().runAction(run.id, 'pause')}
            title="Finish the current phase, then pause"
          >
            <Pause size={13} aria-hidden="true" />
            {controls.pausing ? 'Pausing…' : 'Pause'}
          </button>
        )}
        {controls.stop === 'force' ? (
          <button
            type="button"
            className="lc-rf-btn lc-rf-btn-danger is-urgent"
            disabled={busy === 'force-stop'}
            onClick={() => void store().runAction(run.id, 'force-stop')}
            title="End the run immediately and kill the processes it started"
          >
            <OctagonX size={13} aria-hidden="true" />
            Force stop
          </button>
        ) : controls.stop ? (
          <button
            type="button"
            className={clsx('lc-rf-btn', controls.stop === 'stopping' && 'is-stopping')}
            disabled={!!busy || controls.stop === 'stopping'}
            onClick={() => void store().runAction(run.id, 'stop')}
            title={controls.stop === 'stopping' ? 'Stopping… Force stop appears in a moment' : 'Abort the builder and stop the run'}
          >
            <Square size={10} fill="currentColor" strokeWidth={0} aria-hidden="true" />
            {controls.stop === 'stopping' ? 'Stopping…' : 'Stop'}
          </button>
        ) : null}
        {controls.startAgain && (
          <button
            type="button"
            className="lc-rf-btn"
            disabled={!!busy}
            onClick={() => void store().runAction(run.id, 'start')}
            title="Continue from the best version with your new instructions"
          >
            <RotateCcw size={13} aria-hidden="true" />
            Start again
            <span className="lc-rf-arrow" aria-hidden="true" />
          </button>
        )}
        <RunProjectButton run={run} />

        <span className="lc-rf-chat-divider" aria-hidden="true" />
        <button
          type="button"
          className={clsx('lc-rf-icon-btn', panelOpen && 'is-active')}
          aria-pressed={panelOpen}
          onClick={() => store().togglePanel()}
          title={panelOpen ? 'Hide the settings & dashboard panel' : 'Settings & dashboard'}
          aria-label="Settings and dashboard panel"
        >
          {panelOpen ? <PanelRightClose size={16} aria-hidden="true" /> : <PanelRight size={16} aria-hidden="true" />}
        </button>
        <button
          ref={menuRef}
          type="button"
          className={clsx('lc-rf-icon-btn', menuOpen && 'is-active')}
          aria-haspopup="menu"
          aria-expanded={menuOpen}
          onClick={() => setMenuOpen((v) => !v)}
          title="More"
          aria-label="More actions"
        >
          <Ellipsis size={16} aria-hidden="true" />
        </button>
        <Popover open={menuOpen} onClose={() => setMenuOpen(false)} anchorRef={menuRef} placement="bottom-end" className="lc-rf-menu">
          <div role="menu" aria-label="Run actions">
            <MenuItem icon={<Pencil size={14} aria-hidden="true" />} label="Rename" onSelect={startRename} />
            {run.status === 'draft' && (
              <MenuItem
                icon={<FilePenLine size={14} aria-hidden="true" />}
                label={kind === 'live' ? 'Edit in the LIVE wizard' : 'Edit in the full form'}
                onSelect={editInForm}
              />
            )}
            <MenuItem icon={<Copy size={14} aria-hidden="true" />} label="Duplicate as new run" onSelect={duplicate} />
            {controls.forceStop && (
              <MenuItem
                icon={<OctagonX size={14} aria-hidden="true" />}
                label="Force stop"
                danger
                disabled={busy === 'force-stop'}
                onSelect={() => {
                  setMenuOpen(false);
                  void store().runAction(run.id, 'force-stop');
                }}
              />
            )}
            <div className="lc-menu-sep" />
            <MenuItem
              icon={<Trash2 size={14} aria-hidden="true" />}
              label="Delete run"
              danger
              disabled={!controls.remove || !!busy}
              title={controls.remove ? undefined : 'Stop the run before deleting it'}
              onSelect={() => {
                setMenuOpen(false);
                onRequestDelete();
              }}
            />
          </div>
        </Popover>
      </div>
    </header>
  );
}
