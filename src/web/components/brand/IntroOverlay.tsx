import { useEffect, useState } from 'react';
import { WORDMARK, WORDMARK_SUB } from './identity';
import { ringTicks } from './ringGeometry';
import { Starfield } from './Starfield';

const LS_KEY = 'lc-intro-shown-at';
/** Show the intro at most once per 12 hours */
export const INTRO_INTERVAL_MS = 12 * 60 * 60 * 1000;
const VISIBLE_MS = 2400;
const EXIT_MS = 520;

const TICKS = ringTicks({ count: 120, inner: 180, minorLength: 6, majorLength: 12, majorEvery: 10 });

/** Whether the browser-mode intro animation should play (SPEC-PHASE3.md §8). */
export function shouldShowIntro(opts: {
  now: number;
  lastShownAt: number | null;
  reducedMotion: boolean;
  /** Running inside Electron, which shows its own splash window */
  desktop: boolean;
}): boolean {
  if (opts.desktop || opts.reducedMotion) return false;
  const last = opts.lastShownAt;
  if (last === null || !Number.isFinite(last)) return true;
  // A timestamp in the future means the clock changed — don't let that suppress the intro forever.
  return opts.now - last >= INTRO_INTERVAL_MS || last > opts.now;
}

let decided: boolean | null = null;

/** Decided once per page load (StrictMode double renders and remounts must not replay or cut it short). */
function decideOnce(): boolean {
  if (decided !== null) return decided;
  if (typeof window === 'undefined') return false;
  let last: number | null = null;
  try {
    const raw = window.localStorage.getItem(LS_KEY);
    last = raw === null ? null : Number(raw);
  } catch {
    last = null;
  }
  let reducedMotion = false;
  try {
    reducedMotion = typeof window.matchMedia === 'function' && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  } catch {
    reducedMotion = false;
  }
  decided = shouldShowIntro({ now: Date.now(), lastShownAt: last, reducedMotion, desktop: !!window.localClaudeDesktop });
  if (decided) {
    try {
      window.localStorage.setItem(LS_KEY, String(Date.now()));
    } catch {
      // storage unavailable — the intro may simply play again next time
    }
  }
  return decided;
}

type Phase = 'show' | 'leaving' | 'done';

/**
 * ~2.4 s full-screen brand intro for browser mode: starfield, rings drawing in, glow bloom, tick ring,
 * "SOMNUS / AI DEVTOOL", then a fade into the app. Click or Esc skips it.
 */
export function IntroOverlay() {
  const [phase, setPhase] = useState<Phase>(() => (decideOnce() ? 'show' : 'done'));

  useEffect(() => {
    if (phase === 'done') return;
    const timer = window.setTimeout(() => setPhase(phase === 'show' ? 'leaving' : 'done'), phase === 'show' ? VISIBLE_MS : EXIT_MS);
    return () => window.clearTimeout(timer);
  }, [phase]);

  useEffect(() => {
    if (phase !== 'show') return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key !== 'Escape' && e.key !== 'Enter' && e.key !== ' ') return;
      e.preventDefault();
      e.stopPropagation();
      setPhase('leaving');
    };
    window.addEventListener('keydown', onKey, true);
    return () => window.removeEventListener('keydown', onKey, true);
  }, [phase]);

  if (phase === 'done') return null;

  return (
    <div
      className="lc-intro"
      data-phase={phase}
      role="presentation"
      onClick={() => setPhase((p) => (p === 'show' ? 'leaving' : p))}
    >
      <Starfield density={1.15} />
      <div className="lc-intro-stage" aria-hidden="true">
        <div className="lc-intro-ring">
          <svg className="lc-intro-svg" viewBox="-200 -200 400 400" focusable="false">
            <defs>
              <radialGradient id="lc-intro-halo" cx="0" cy="0" r="200" gradientUnits="userSpaceOnUse">
                <stop offset="0.8" className="lc-ring-halo-start" />
                <stop offset="0.855" className="lc-ring-halo-peak" />
                <stop offset="0.9" className="lc-ring-halo-tail" />
                <stop offset="1" className="lc-ring-halo-end" />
              </radialGradient>
              <radialGradient id="lc-intro-disc" cx="0" cy="0" r="170" gradientUnits="userSpaceOnUse">
                <stop offset="0.55" className="lc-ring-disc-core" />
                <stop offset="0.8" className="lc-ring-disc-mid" />
                <stop offset="1" className="lc-ring-disc-edge" />
              </radialGradient>
              <filter id="lc-intro-blur" x="-50%" y="-50%" width="200%" height="200%">
                <feGaussianBlur stdDeviation="5" />
              </filter>
            </defs>
            <g className="lc-intro-halo">
              <circle r="200" fill="url(#lc-intro-halo)" />
            </g>
            <circle r="170" fill="url(#lc-intro-disc)" />
            <g className="lc-intro-ticks">
              {TICKS.map((t, i) => (
                <line key={i} x1={t.x1} y1={t.y1} x2={t.x2} y2={t.y2} className={t.major ? 'is-major' : undefined} />
              ))}
            </g>
            <circle className="lc-intro-glow" r="170" filter="url(#lc-intro-blur)" />
            <circle className="lc-intro-draw lc-intro-outer" r="170" pathLength={1} transform="rotate(-90)" />
            <circle className="lc-intro-draw lc-intro-inner" r="104" pathLength={1} transform="rotate(90) scale(-1 1)" />
          </svg>
        </div>
        <div className="lc-intro-title">{WORDMARK}</div>
        <div className="lc-intro-sub">{WORDMARK_SUB}</div>
      </div>
      <span className="lc-hud-label lc-intro-skip">Click to skip</span>
    </div>
  );
}
