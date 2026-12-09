import type { ReinforceIteration } from '../../../../shared/protocol';
import type { LivePolicyVersion } from '../../../../shared/reinforce';
import type { LiveTab } from '../LivePanel';
import type { LightboxImage } from '../ScreenshotLightbox';
import type { CoordinatorEntry } from './threadLogic';

/** A child (builder) session to show in the session view: transcript, browser or terminals. */
export interface SessionViewTarget {
  sessionId: string;
  title: string;
  tab: LiveTab;
}

/** Actions that open modals owned by the run page, shared by the thread, the dashboard and the side panel. */
export interface RunChatActions {
  openSession(target: SessionViewTarget): void;
  requestRestore(iteration: ReinforceIteration): void;
  openImages(images: LightboxImage[], index: number): void;
  requestVersionAction(version: LivePolicyVersion, action: 'promote' | 'rollback'): void;
  /** APPLY on a proposed patch (asks first when it would enable live actions) */
  requestApplyPatch(entry: CoordinatorEntry): void;
}
