/**
 * Whether images can be attached in the composer (SPEC-PHASE2 §P7 "Composer"): always when the session's model has
 * vision; otherwise when automatic vision routing is on and a vision model is installed (the images are described
 * for the model). Pure — no store import — so it is unit-tested (tests/web/image-policy.test.ts).
 */
import type { GlobalSettings, ModelInfo } from '../../../shared/protocol';
import type { AppState } from '../../state/storeTypes';

/** Preferred model for automatic image routing when `settings.visionModel` is null (mirrors the server). */
export const DEFAULT_VISION_MODEL = 'qwen3-vl:latest';

function shortName(name: string): string {
  return name.replace(/:latest$/i, '');
}

/**
 * The vision model the server routes images to: `settings.visionModel` when installed with vision, else
 * `qwen3-vl:latest` if installed, else the first installed vision model, else null.
 */
export function pickVisionModelName(
  models: readonly ModelInfo[],
  settings: Pick<GlobalSettings, 'visionModel'> | null | undefined,
): string | null {
  const vision = models.filter((m) => m.capabilities.vision);
  if (settings?.visionModel) {
    const configured = vision.find((m) => m.name === settings.visionModel);
    if (configured) return configured.name;
  }
  const preferred = vision.find((m) => m.name === DEFAULT_VISION_MODEL);
  if (preferred) return preferred.name;
  return vision[0]?.name ?? null;
}

/** Model of the active session, or of the current mode's draft. */
function currentModelName(s: AppState): string {
  const active = s.activeSessionId ? s.sessionsById[s.activeSessionId] : undefined;
  if (active) return active.settings.model;
  return s.drafts[s.mode]?.settings.model ?? '';
}

export interface ImageAttachPolicy {
  allowed: boolean;
  /** Allowed via routing: "Images will be described by qwen3-vl". Blocked: why, and what to do. Null when direct. */
  hint: string | null;
}

export function canAttachImages(s: AppState): ImageAttachPolicy {
  const modelName = currentModelName(s);
  const info = modelName ? s.models.find((m) => m.name === modelName) : undefined;
  if (info?.capabilities.vision) return { allowed: true, hint: null };

  const visionName = pickVisionModelName(s.models, s.settings);
  const routing = !!s.settings?.autoVisionRouting;
  if (routing && visionName) {
    return { allowed: true, hint: `Images will be described by ${shortName(visionName)}` };
  }

  const subject = modelName ? shortName(modelName) : 'The selected model';
  if (!visionName) {
    return {
      allowed: false,
      hint: modelName
        ? `${subject} can't read images and no vision model is installed. Install one (e.g. ollama pull qwen3-vl) to attach images.`
        : 'Install a vision model (e.g. ollama pull qwen3-vl) to attach images.',
    };
  }
  return {
    allowed: false,
    hint: `${subject} can't read images. Switch to ${shortName(visionName)}, or turn on automatic image description in Settings → Vision.`,
  };
}
