import { Component, lazy, Suspense, useEffect, type ErrorInfo, type ReactNode } from 'react';
import { clsx } from 'clsx';
import { PanelLeftOpen } from 'lucide-react';
import ConnectionBanner from './components/ConnectionBanner';
import SetupBanner from './components/SetupBanner';
import SafetyNotice from './components/SafetyNotice';
import ConversationView from './components/conversation/ConversationView';
import RightPanel from './components/panels/RightPanel';
import Header from './components/Header';
import SettingsDialog from './components/SettingsDialog';
import Sidebar, { SECTIONS, startNewItem } from './components/Sidebar';
import Toasts from './components/Toasts';
import WorkspacePicker from './components/WorkspacePicker';
import { IntroOverlay, LogoMark, MiniRing, PRODUCT_NAME } from './components/brand';
import { selectActiveSession, selectIsRunning, useApp } from './state/store';
import type { AppSection } from './state/storeTypes';

// Reinforce and Train are dedicated full-screen workspaces with their own dashboards. They load on first visit, so
// Chat/Code start fast and a failing workspace bundle can never take the conversation UI down with it.
const ReinforceView = lazy(() => import('./components/reinforce/ReinforceView'));
const TrainView = lazy(() => import('./components/train/TrainView'));
const PcView = lazy(() => import('./components/pc/PcView'));
const LibraryView = lazy(() => import('./components/library/LibraryView'));
const GuideView = lazy(() => import('./components/guide/GuideView'));
const CleanView = lazy(() => import('./components/clean/CleanView'));
const DataView = lazy(() => import('./components/data/DataView'));

/** Double-press window for Esc → force stop (SPEC-PHASE3.md §1.4) */
const FORCE_STOP_ESC_MS = 1000;

function documentTitle(section: AppSection, sessionTitle: string | null): string {
  if (section === 'reinforce') return `Reinforce · ${PRODUCT_NAME}`;
  if (section === 'train') return `Train · ${PRODUCT_NAME}`;
  if (section === 'pc') return `This PC · ${PRODUCT_NAME}`;
  if (section === 'library') return `Library · ${PRODUCT_NAME}`;
  if (section === 'guide') return `Guide · ${PRODUCT_NAME}`;
  if (section === 'clean') return `Clean data · ${PRODUCT_NAME}`;
  if (section === 'data') return `Saved data · ${PRODUCT_NAME}`;
  return sessionTitle ? `${sessionTitle} · ${PRODUCT_NAME}` : PRODUCT_NAME;
}

function sectionLabel(section: AppSection): string {
  return SECTIONS.find((s) => s.id === section)?.label ?? section;
}

/**
 * App shell (SPEC.md §11.2, SPEC-PHASE3.md §2/§3): sidebar · section content · right panel (code), plus global
 * dialogs, toasts, the connection banner and the browser-mode intro (IntroOverlay skips itself inside Electron,
 * which shows its own splash window).
 */
export default function App() {
  const initialized = useApp((s) => s.initialized);
  const section = useApp((s) => s.section);
  const title = useApp((s) => selectActiveSession(s)?.title ?? null);

  useEffect(() => {
    void useApp.getState().init();
  }, []);

  useEffect(() => {
    document.title = documentTitle(section, title);
  }, [section, title]);

  useGlobalShortcuts();

  return (
    <>
      {initialized ? <AppShell section={section} /> : <Splash />}
      <IntroOverlay />
    </>
  );
}

function Splash() {
  return (
    <div className="lc-splash" aria-busy="true" aria-label={`Loading ${PRODUCT_NAME}`}>
      <div className="lc-splash-mark" aria-hidden="true">
        <MiniRing size={64} />
        <LogoMark size={22} />
      </div>
      <span className="lc-eyebrow lc-splash-text">Connecting</span>
      <Toasts />
    </div>
  );
}

function AppShell({ section }: { section: AppSection }) {
  const mode = useApp((s) => s.mode);
  const sidebarCollapsed = useApp((s) => s.ui.sidebarCollapsed);
  const conversation = section === 'chat' || section === 'code';

  return (
    <div
      className="lc-app"
      data-sidebar={sidebarCollapsed ? 'collapsed' : 'open'}
      data-mode={mode}
      data-section={section}
    >
      <Sidebar />
      <div className="lc-scrim" onClick={() => useApp.getState().toggleSidebar()} aria-hidden="true" />
      {sidebarCollapsed && !conversation && <CollapsedRail section={section} />}
      <main className="lc-main">
        <ConnectionBanner />
        <SetupBanner section={section} />
        {conversation ? (
          <>
            <Header />
            <div className="lc-center">
              <ConversationView />
            </div>
          </>
        ) : (
          <div className="lc-center lc-feature" data-section={section}>
            <FeatureBoundary key={section} section={section}>
              <Suspense fallback={<FeatureLoading section={section} />}>
                {section === 'reinforce' ? (
                  <ReinforceView />
                ) : section === 'pc' ? (
                  <PcView />
                ) : section === 'library' ? (
                  <LibraryView />
                ) : section === 'guide' ? (
                  <GuideView />
                ) : section === 'clean' ? (
                  <CleanView />
                ) : section === 'data' ? (
                  <DataView />
                ) : (
                  <TrainView />
                )}
              </Suspense>
            </FeatureBoundary>
          </div>
        )}
      </main>
      {section === 'code' && <RightPanel />}
      <SettingsDialog />
      <WorkspacePicker />
      <SafetyNotice />
      <Toasts />
    </div>
  );
}

function FeatureLoading({ section }: { section: AppSection }) {
  return (
    <div className="lc-feature-state" aria-busy="true" aria-live="polite">
      <MiniRing size={28} />
      <span className="lc-eyebrow">Loading {sectionLabel(section)}</span>
    </div>
  );
}

interface FeatureBoundaryProps {
  section: AppSection;
  children: ReactNode;
}

interface FeatureBoundaryState {
  error: Error | null;
}

/** Keeps a crashing Reinforce/Train workspace contained: the sidebar and the other sections keep working. */
class FeatureBoundary extends Component<FeatureBoundaryProps, FeatureBoundaryState> {
  override state: FeatureBoundaryState = { error: null };

  static getDerivedStateFromError(error: unknown): FeatureBoundaryState {
    return { error: error instanceof Error ? error : new Error(String(error)) };
  }

  override componentDidCatch(error: Error, info: ErrorInfo): void {
    console.error(`[${PRODUCT_NAME}] the ${this.props.section} workspace failed to render`, error, info.componentStack);
  }

  override render(): ReactNode {
    const { error } = this.state;
    if (!error) return this.props.children;
    return (
      <div className="lc-feature-state" role="alert">
        <span className="lc-eyebrow">{sectionLabel(this.props.section)} · unavailable</span>
        <p className="lc-feature-state-title">This workspace couldn't be loaded.</p>
        {error.message && <p className="lc-feature-state-detail">{error.message}</p>}
        <button type="button" className="lc-btn lc-btn-mono lc-arrow" onClick={() => window.location.reload()}>
          Reload
        </button>
      </div>
    );
  }
}

/** Slim section rail shown in Reinforce/Train while the sidebar is collapsed (those views have no app header). */
function CollapsedRail({ section }: { section: AppSection }) {
  return (
    <nav className="lc-rail" aria-label="Sections">
      <button
        type="button"
        className="lc-icon-btn"
        onClick={() => useApp.getState().toggleSidebar()}
        title="Open sidebar (Ctrl+B)"
        aria-label="Open sidebar"
      >
        <PanelLeftOpen size={17} />
      </button>
      <span className="lc-rail-sep" aria-hidden="true" />
      {SECTIONS.map((item, i) => {
        const active = item.id === section;
        return (
          <button
            key={item.id}
            type="button"
            className={clsx('lc-rail-item', active && 'is-active')}
            aria-current={active ? 'page' : undefined}
            title={item.label}
            aria-label={item.label}
            onClick={() => useApp.getState().setSection(item.id)}
          >
            {String(i + 1).padStart(2, '0')}
          </button>
        );
      })}
    </nav>
  );
}

/**
 * Ctrl+N / Ctrl+Shift+O new item for the current section, Ctrl+B sidebar, Ctrl+, settings,
 * Esc aborts the active run and a second Esc within 1 s force-stops it.
 */
function useGlobalShortcuts(): void {
  useEffect(() => {
    let lastEscAt = 0;

    const onKeyDown = (e: KeyboardEvent) => {
      if (e.isComposing) return;
      const s = useApp.getState();
      const mod = e.ctrlKey || e.metaKey;

      if (mod && !e.altKey) {
        const key = e.key.toLowerCase();
        if ((key === 'n' && !e.shiftKey) || (key === 'o' && e.shiftKey)) {
          e.preventDefault();
          if (s.ui.settingsOpen) s.setSettingsOpen(false);
          if (s.ui.workspacePickerOpen) s.setWorkspacePickerOpen(false);
          startNewItem();
          return;
        }
        if (key === 'b' && !e.shiftKey) {
          e.preventDefault();
          s.toggleSidebar();
          return;
        }
        if (e.key === ',' && !e.shiftKey) {
          e.preventDefault();
          s.setSettingsOpen(!s.ui.settingsOpen);
        }
        return;
      }

      if (e.key === 'Escape' && !e.defaultPrevented && !e.shiftKey && !e.altKey) {
        if (s.section !== 'chat' && s.section !== 'code') return;
        if (!selectIsRunning(s)) {
          lastEscAt = 0;
          return;
        }
        if (s.ui.settingsOpen || s.ui.workspacePickerOpen) return;
        if (document.querySelector('.lc-popover, .lc-modal-backdrop')) return;
        const active = document.activeElement;
        if (active instanceof Element && active.closest('[role="menu"], [role="listbox"], [role="dialog"]')) return;
        e.preventDefault();
        const now = Date.now();
        if (lastEscAt > 0 && now - lastEscAt <= FORCE_STOP_ESC_MS) {
          lastEscAt = 0;
          s.forceStop();
        } else {
          lastEscAt = now;
          s.abort();
        }
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, []);
}
