import { useCallback, useMemo, useRef, useState, type RefObject } from 'react';
import { Check, ChevronDown, FolderOpen, FolderSearch, RefreshCw, TriangleAlert } from 'lucide-react';
import type { Mode, Session } from '../../../shared/protocol';
import { Popover } from '../common/Popover';
import { HudRing, Horizon, Starfield, type HudRingLabel } from '../brand';
import { selectCurrentSettings, selectCurrentWorkspace, useApp } from '../../state/store';
import type { AppSection } from '../../state/storeTypes';
import { basename, shortModelName, shortenPath } from '../../lib/format';
import { Composer, type ComposerHandle } from './Composer';
import { draftKeyFor } from './composerLogic';

const EMPTY_RECENTS: string[] = [];

interface HeroCopy {
  eyebrow: string;
  /** Display headline, one entry per line; the last line is bold */
  lines: string[];
  lede: string;
}

const HERO: Record<Mode, HeroCopy> = {
  chat: {
    eyebrow: 'Local AI. On your machine.',
    lines: ['Ask anything.', 'Think locally.', 'Stay private.'],
    lede: 'Talk to the models installed on this computer. Every word stays on your machine.',
  },
  code: {
    eyebrow: 'Out of the box. In minutes.',
    lines: ['Describe it.', 'It builds.', 'It tests.', 'Shipped.'],
    lede: 'An autonomous developer agent for your project folder. It reads the code, makes the change, runs the app and checks its own work.',
  },
};

const CODE_SUGGESTIONS: { label: string; prompt: string }[] = [
  {
    label: 'Explain this codebase',
    prompt: 'Explain this codebase: what it does, how it is structured, and the key files and entry points I should know about.',
  },
  {
    label: 'Find and fix a bug',
    prompt: 'Find and fix a bug in this project. Look for likely problems, pick the most important one, fix it, and verify the fix by running the relevant code or tests.',
  },
  { label: 'Write tests for …', prompt: 'Write tests for ' },
  {
    label: 'Run the app and check for errors',
    prompt: 'Run the app, check the output for errors or warnings, and fix any problems you find.',
  },
];

const CHAT_SUGGESTIONS: { label: string; prompt: string }[] = [
  { label: 'Explain a concept', prompt: 'Explain ' },
  { label: 'Help me write', prompt: 'Help me write ' },
  { label: 'Brainstorm ideas', prompt: 'Brainstorm ideas for ' },
  { label: 'Summarize text', prompt: 'Summarize the following text:\n\n' },
];

const RING_SECTIONS: { id: AppSection; label: string }[] = [
  { id: 'chat', label: 'Chat' },
  { id: 'code', label: 'Code' },
  { id: 'reinforce', label: 'Reinforce' },
  { id: 'train', label: 'Train' },
  { id: 'library', label: 'Library (RAG)' },
  { id: 'pc', label: 'This PC' },
];

function WorkspaceSelector() {
  const workspace = useApp(selectCurrentWorkspace);
  const recents = useApp((s) => s.settings?.recentWorkspaces ?? EMPTY_RECENTS);
  const setWorkspace = useApp((s) => s.setWorkspace);
  const setWorkspacePickerOpen = useApp((s) => s.setWorkspacePickerOpen);
  const addToast = useApp((s) => s.addToast);
  const anchorRef = useRef<HTMLButtonElement>(null);
  const [open, setOpen] = useState(false);
  const close = useCallback(() => setOpen(false), []);

  const onClick = () => {
    if (recents.length === 0) {
      setWorkspacePickerOpen(true);
      return;
    }
    setOpen((o) => !o);
  };

  const choose = async (path: string) => {
    setOpen(false);
    try {
      await setWorkspace(path);
    } catch (err) {
      addToast('error', err instanceof Error ? err.message : String(err));
    }
  };

  return (
    <>
      <button
        ref={anchorRef}
        type="button"
        className="lc-workspace-btn"
        data-empty={!workspace || undefined}
        onClick={onClick}
        title={workspace ?? 'Select a project folder'}
        aria-haspopup={recents.length > 0 ? 'menu' : 'dialog'}
        aria-expanded={open}
      >
        <span className="lc-workspace-btn-label" aria-hidden="true">
          Project
        </span>
        <FolderOpen size={15} aria-hidden className="lc-workspace-btn-icon" />
        {workspace ? (
          <span className="lc-workspace-btn-text">
            <span className="lc-workspace-btn-name">{basename(workspace) || workspace}</span>
            <span className="lc-workspace-btn-path">{shortenPath(workspace, 56)}</span>
          </span>
        ) : (
          <span className="lc-workspace-btn-text">
            <span className="lc-workspace-btn-name">Select a project folder</span>
          </span>
        )}
        {recents.length > 0 && <ChevronDown size={14} aria-hidden className="lc-workspace-btn-caret" />}
      </button>
      <Popover open={open} onClose={close} anchorRef={anchorRef} placement="bottom-start" className="lc-picker lc-recent-menu">
        <div className="lc-menu-label">Recent projects</div>
        <div role="menu" className="lc-picker-list">
          {recents.map((p) => (
            <button
              key={p}
              type="button"
              role="menuitem"
              className="lc-menu-item lc-recent-item"
              onClick={() => void choose(p)}
              title={p}
            >
              <FolderOpen size={14} aria-hidden className="lc-recent-icon" />
              <span className="lc-picker-item-main">
                <span className="lc-picker-item-title">{basename(p) || p}</span>
                <span className="lc-picker-item-desc">{shortenPath(p, 60)}</span>
              </span>
              <span className="lc-picker-item-trail">
                {workspace && workspace.toLowerCase() === p.toLowerCase() && <Check size={15} aria-hidden />}
              </span>
            </button>
          ))}
        </div>
        <div className="lc-menu-sep" />
        <button
          type="button"
          role="menuitem"
          className="lc-menu-item"
          onClick={() => {
            setOpen(false);
            setWorkspacePickerOpen(true);
          }}
        >
          <FolderSearch size={14} aria-hidden className="lc-recent-icon" />
          <span className="lc-picker-item-title">Choose a different folder…</span>
        </button>
      </Popover>
    </>
  );
}

function OllamaBanner() {
  const ollama = useApp((s) => s.ollama);
  const refreshModels = useApp((s) => s.refreshModels);
  const [retrying, setRetrying] = useState(false);
  if (!ollama || ollama.ok) return null;
  const retry = async () => {
    setRetrying(true);
    try {
      await refreshModels();
    } finally {
      setRetrying(false);
    }
  };
  return (
    <div className="lc-empty-banner" role="status">
      <TriangleAlert size={14} aria-hidden />
      <span>
        Can't reach Ollama{ollama.url ? ` at ${ollama.url}` : ''}. Start Ollama, then retry.
      </span>
      <button type="button" className="lc-btn lc-btn-ghost lc-empty-banner-btn" onClick={() => void retry()} disabled={retrying}>
        <RefreshCw size={12} className={retrying ? 'lc-e2-spin' : undefined} aria-hidden />
        Retry
      </button>
    </div>
  );
}

export interface EmptyStateProps {
  session: Session | null;
  mode: Mode;
  composerRef: RefObject<ComposerHandle | null>;
}

/** Somnus hero for a new chat / code session: starfield, horizon, headline, composer and the section HUD ring. */
export function EmptyState({ session, mode, composerRef }: EmptyStateProps) {
  const section = useApp((s) => s.section);
  const model = useApp((s) => selectCurrentSettings(s).model);
  const suggestions = mode === 'code' ? CODE_SUGGESTIONS : CHAT_SUGGESTIONS;
  const hero = HERO[mode];
  const draftKey = draftKeyFor(session?.id ?? null, mode);

  const ringLabels = useMemo<HudRingLabel[]>(
    () =>
      RING_SECTIONS.map((r) => ({
        id: r.id,
        label: r.label,
        active: r.id === section,
        onClick: () => useApp.getState().setSection(r.id),
      })),
    [section],
  );

  return (
    <div className="lc-empty" data-mode={mode}>
      <div className="lc-empty-backdrop" aria-hidden="true">
        <Starfield />
        <Horizon />
      </div>
      <div className="lc-empty-scroll">
        <div className="lc-empty-grid">
          <section className="lc-empty-main" aria-labelledby="lc-empty-headline">
            <p className="lc-eyebrow lc-empty-eyebrow">{hero.eyebrow}</p>
            <h1 id="lc-empty-headline" className="lc-display lc-empty-headline">
              {hero.lines.map((line, i) => (
                <span key={line} className="lc-empty-line">
                  {i === hero.lines.length - 1 ? <strong>{line}</strong> : line}
                </span>
              ))}
            </h1>
            <p className="lc-empty-lede">{hero.lede}</p>
            {mode === 'code' && (
              <div className="lc-empty-workspace">
                <WorkspaceSelector />
              </div>
            )}
            <Composer key={draftKey} session={session} mode={mode} variant="hero" handleRef={composerRef} />
            <div className="lc-empty-chips" role="list">
              {suggestions.map((s, i) => (
                <button
                  key={s.label}
                  type="button"
                  role="listitem"
                  className="lc-empty-chip"
                  onClick={() => composerRef.current?.setText(s.prompt)}
                  title={s.prompt.trim()}
                >
                  <span className="lc-empty-chip-index" aria-hidden="true">
                    {String(i + 1).padStart(2, '0')}
                  </span>
                  {s.label}
                </button>
              ))}
            </div>
            <OllamaBanner />
          </section>
          <aside className="lc-empty-aside" aria-label="Sections">
            <HudRing size={440} labels={ringLabels} />
            <div className="lc-empty-telemetry" aria-hidden="true">
              <span className="lc-hud-label">
                {mode === 'code' ? 'Agent' : 'Model'} · {model ? shortModelName(model) : 'none'}
              </span>
              <span className="lc-hud-label">
                <span className="lc-empty-telemetry-dot" />
                On-device
              </span>
            </div>
          </aside>
        </div>
      </div>
    </div>
  );
}
