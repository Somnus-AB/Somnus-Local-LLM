import { useEffect, useRef } from 'react';

export interface Star {
  x: number;
  y: number;
  r: number;
  alpha: number;
  phase: number;
  speed: number;
}

/** Stars for a 1440×900 area at density 1 (~220 per SPEC-PHASE3.md §2); scales with the area. */
const BASE_STARS = 220;
const REFERENCE_AREA = 1440 * 900;
const MAX_STARS = 900;
/** ~30 fps is plenty for a gentle twinkle */
const FRAME_MS = 33;

/** Number of stars for a canvas of `width`×`height` CSS px. */
export function starCount(width: number, height: number, density = 1): number {
  if (!(width > 0) || !(height > 0) || !(density > 0)) return 0;
  const scaled = Math.round((BASE_STARS * density * (width * height)) / REFERENCE_AREA);
  return Math.max(0, Math.min(MAX_STARS, scaled));
}

export function createStars(width: number, height: number, density = 1, rand: () => number = Math.random): Star[] {
  const n = starCount(width, height, density);
  const stars: Star[] = new Array(n);
  for (let i = 0; i < n; i++) {
    const bright = rand() < 0.07;
    stars[i] = {
      x: rand() * width,
      y: rand() * height,
      r: bright ? 0.85 + rand() * 0.55 : 0.25 + rand() * 0.55,
      alpha: bright ? 0.55 + rand() * 0.35 : 0.12 + rand() * 0.5,
      phase: rand() * Math.PI * 2,
      speed: 0.25 + rand() * 0.9,
    };
  }
  return stars;
}

/**
 * Full-bleed twinkling starfield (canvas). Fills its positioned parent, is devicePixelRatio aware, pauses while the
 * tab is hidden or the canvas is scrolled out of view, draws a static frame for prefers-reduced-motion, and takes its
 * color from the `--star` token (re-read when the theme changes).
 * `density` multiplies the star count (default 1).
 */
export function Starfield({ density = 1 }: { density?: number }) {
  const canvasRef = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || typeof window === 'undefined') return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const reduceMotion =
      typeof window.matchMedia === 'function' && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    const start = performance.now();
    let width = 0;
    let height = 0;
    let stars: Star[] = [];
    let color = '#ffffff';
    let raf = 0;
    let lastFrame = 0;
    let pageVisible = document.visibilityState !== 'hidden';
    let inView = true;

    const readColor = () => {
      color = getComputedStyle(canvas).color || '#ffffff';
    };

    const draw = (now: number) => {
      ctx.clearRect(0, 0, width, height);
      if (stars.length === 0) return;
      const t = (now - start) / 1000;
      ctx.fillStyle = color;
      for (const s of stars) {
        const twinkle = reduceMotion ? 0.85 : 0.6 + 0.4 * Math.sin(t * s.speed + s.phase);
        ctx.globalAlpha = s.alpha * twinkle;
        ctx.beginPath();
        ctx.arc(s.x, s.y, s.r, 0, Math.PI * 2);
        ctx.fill();
      }
      ctx.globalAlpha = 1;
    };

    const frame = (now: number) => {
      raf = 0;
      if (!pageVisible || !inView) return;
      if (now - lastFrame >= FRAME_MS) {
        lastFrame = now;
        draw(now);
      }
      raf = window.requestAnimationFrame(frame);
    };

    const kick = () => {
      if (reduceMotion || raf !== 0 || !pageVisible || !inView) return;
      raf = window.requestAnimationFrame(frame);
    };

    const resize = () => {
      const rect = canvas.getBoundingClientRect();
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const nextW = Math.round(rect.width);
      const nextH = Math.round(rect.height);
      if (nextW === width && nextH === height && canvas.width === Math.max(1, Math.round(nextW * dpr))) return;
      width = nextW;
      height = nextH;
      canvas.width = Math.max(1, Math.round(width * dpr));
      canvas.height = Math.max(1, Math.round(height * dpr));
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      stars = createStars(width, height, density);
      draw(performance.now());
    };

    const resizeObserver = typeof ResizeObserver === 'function' ? new ResizeObserver(resize) : null;
    resizeObserver?.observe(canvas);
    if (!resizeObserver) window.addEventListener('resize', resize);

    const intersectionObserver =
      typeof IntersectionObserver === 'function'
        ? new IntersectionObserver((entries) => {
            inView = entries.some((e) => e.isIntersecting);
            kick();
          })
        : null;
    intersectionObserver?.observe(canvas);

    const onVisibility = () => {
      pageVisible = document.visibilityState !== 'hidden';
      kick();
    };
    document.addEventListener('visibilitychange', onVisibility);

    const themeObserver = new MutationObserver(() => {
      readColor();
      draw(performance.now());
    });
    themeObserver.observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });

    readColor();
    resize();
    kick();

    return () => {
      if (raf !== 0) window.cancelAnimationFrame(raf);
      resizeObserver?.disconnect();
      if (!resizeObserver) window.removeEventListener('resize', resize);
      intersectionObserver?.disconnect();
      themeObserver.disconnect();
      document.removeEventListener('visibilitychange', onVisibility);
    };
  }, [density]);

  return <canvas ref={canvasRef} className="lc-starfield" aria-hidden="true" />;
}
