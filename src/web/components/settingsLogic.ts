/**
 * Pure helpers for SettingsDialog's Vision / Browser / Training sections (unit-tested: tests/web/settings-logic.test.ts).
 * The limits mirror the server's validation in src/server/config.ts.
 */
import type { GlobalSettings, ModelInfo } from '../../shared/protocol';

export const BROWSER_VIEWPORT_LIMITS = { minWidth: 320, maxWidth: 3840, minHeight: 240, maxHeight: 2160 } as const;

export const VIEWPORT_PRESETS: readonly { label: string; width: number; height: number }[] = [
  { label: 'Laptop', width: 1280, height: 800 },
  { label: 'Desktop', width: 1920, height: 1080 },
  { label: 'Tablet', width: 768, height: 1024 },
  { label: 'Phone', width: 390, height: 844 },
];

/** '' (use the browser channel) or an absolute path to a browser executable. Quotes around the path are allowed. */
export function validateExecutablePath(value: string): string | null {
  let t = value.trim();
  if (t.length >= 2 && t.startsWith('"') && t.endsWith('"')) t = t.slice(1, -1).trim();
  if (!t) return null;
  if (t.length > 4096) return 'That path is too long.';
  // eslint-disable-next-line no-control-regex
  if (/[\u0000-\u001f]/.test(t)) return 'The path contains invalid characters.';
  const absolute = /^[a-zA-Z]:[\\/]/.test(t) || t.startsWith('\\\\') || t.startsWith('/') || t === '~' || /^~[\\/]/.test(t);
  if (!absolute) return 'Use the full path to the browser, e.g. C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe';
  return null;
}

/** Clamp one viewport dimension to the server limits (integer). */
export function clampViewport(axis: 'width' | 'height', value: number): number {
  const L = BROWSER_VIEWPORT_LIMITS;
  const [min, max] = axis === 'width' ? [L.minWidth, L.maxWidth] : [L.minHeight, L.maxHeight];
  const n = Number.isFinite(value) ? Math.round(value) : min;
  return Math.min(max, Math.max(min, n));
}

/**
 * A Hugging Face access token as typed/pasted into Settings → Training: required, no whitespace or control characters,
 * at most 512 characters (like the server). Tokens usually start with "hf_"; others are accepted with a warning.
 */
export function validateHuggingFaceToken(value: string): { error: string | null; warning: string | null } {
  const t = value.trim();
  if (!t) return { error: 'Paste a token first.', warning: null };
  if (t.length > 512) return { error: 'That token is too long.', warning: null };
  // eslint-disable-next-line no-control-regex
  if (/[\s\u0000-\u001f\u007f]/.test(t)) return { error: 'Tokens never contain spaces or line breaks.', warning: null };
  if (!/^hf_/i.test(t)) return { error: null, warning: 'Hugging Face tokens normally start with "hf_".' };
  return { error: null, warning: null };
}

export interface VisionModelChoice {
  value: string;
  label: string;
}

/**
 * Options for the vision model select: installed vision-capable models (the configured one first when it isn't
 * installed or has no vision, marked as such).
 */
export function visionModelChoices(
  models: readonly ModelInfo[],
  current: GlobalSettings['visionModel'],
): VisionModelChoice[] {
  const vision = models.filter((m) => m.capabilities.vision);
  const out: VisionModelChoice[] = [];
  if (current && !vision.some((m) => m.name === current)) {
    const installed = models.some((m) => m.name === current);
    out.push({ value: current, label: `${current} (${installed ? 'no vision support' : 'not installed'})` });
  }
  for (const m of vision) {
    const parts = [m.name];
    if (m.parameterSize) parts.push(m.parameterSize);
    if (m.isCloud) parts.push('cloud');
    out.push({ value: m.name, label: parts.join(' · ') });
  }
  return out;
}
