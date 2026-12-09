import { describe, expect, it } from 'vitest';
import { createStars, starCount } from '../../src/web/components/brand/Starfield';
import { INTRO_INTERVAL_MS, shouldShowIntro } from '../../src/web/components/brand/IntroOverlay';
import { PRODUCT_NAME, WORDMARK, WORDMARK_SUB } from '../../src/web/components/brand/identity';
import { ringLabelPlacements, ringTicks } from '../../src/web/components/brand/ringGeometry';

describe('brand identity', () => {
  it('uses the Somnus AI DevTool name', () => {
    expect(PRODUCT_NAME).toBe('Somnus AI DevTool');
    expect(WORDMARK).toBe('SOMNUS');
    expect(WORDMARK_SUB).toBe('AI DEVTOOL');
  });
});

describe('ringTicks', () => {
  it('creates 120 ticks with every 10th one major', () => {
    const ticks = ringTicks({ count: 120, inner: 180, minorLength: 6, majorLength: 13, majorEvery: 10 });
    expect(ticks).toHaveLength(120);
    expect(ticks.filter((t) => t.major)).toHaveLength(12);
    expect(ticks[0].major).toBe(true);
    expect(ticks[1].major).toBe(false);
    expect(ticks[10].major).toBe(true);
  });

  it('starts at 12 o’clock and runs clockwise with the right lengths', () => {
    const ticks = ringTicks({ count: 4, inner: 100, minorLength: 5, majorLength: 10, majorEvery: 2 });
    // 12 o'clock: straight up (negative y in SVG space)
    expect(ticks[0]).toEqual({ x1: 0, y1: -100, x2: 0, y2: -110, major: true });
    // 3 o'clock: to the right, minor
    expect(ticks[1]).toEqual({ x1: 100, y1: 0, x2: 105, y2: 0, major: false });
    // 6 o'clock: down
    expect(ticks[2].y1).toBe(100);
    expect(ticks[2].y2).toBe(110);
  });

  it('never produces negative zero or NaN and handles bad counts', () => {
    const ticks = ringTicks({ count: 8, inner: 10, minorLength: 1, majorLength: 2, majorEvery: 0 });
    for (const t of ticks) {
      for (const v of [t.x1, t.y1, t.x2, t.y2]) {
        expect(Number.isFinite(v)).toBe(true);
        expect(Object.is(v, -0)).toBe(false);
      }
      expect(t.major).toBe(false);
    }
    expect(ringTicks({ count: 0, inner: 1, minorLength: 1, majorLength: 1, majorEvery: 1 })).toEqual([]);
    expect(ringTicks({ count: Number.NaN, inner: 1, minorLength: 1, majorLength: 1, majorEvery: 1 })).toEqual([]);
  });
});

describe('ringLabelPlacements', () => {
  const opts = { radius: 198, reach: 224, arm: 22, viewBox: 500 };

  it('places four labels at the diagonals, starting top-left and going clockwise', () => {
    const p = ringLabelPlacements(4, opts);
    expect(p).toHaveLength(4);
    expect(p.map((x) => x.side)).toEqual(['left', 'right', 'right', 'left']);
    // top-left, top-right above the centre; bottom-right, bottom-left below it
    expect(p[0].topPct).toBeLessThan(50);
    expect(p[1].topPct).toBeLessThan(50);
    expect(p[2].topPct).toBeGreaterThan(50);
    expect(p[3].topPct).toBeGreaterThan(50);
    expect(p[0].leftPct).toBeLessThan(50);
    expect(p[1].leftPct).toBeGreaterThan(50);
  });

  it('draws a leader from the ring edge out to a horizontal arm pointing away from the ring', () => {
    const [topLeft, topRight] = ringLabelPlacements(4, opts);
    const [a, b, c] = topLeft.points;
    expect(Math.hypot(a[0], a[1])).toBeCloseTo(opts.radius, 0);
    expect(Math.hypot(b[0], b[1])).toBeCloseTo(opts.reach, 0);
    expect(c[1]).toBe(b[1]);
    expect(c[0]).toBeCloseTo(b[0] - opts.arm, 5);
    expect(topRight.points[2][0]).toBeCloseTo(topRight.points[1][0] + opts.arm, 5);
    // anchor percentage matches the arm end
    expect(topLeft.leftPct).toBeCloseTo(50 + (c[0] / opts.viewBox) * 100, 1);
    expect(topLeft.topPct).toBeCloseTo(50 + (c[1] / opts.viewBox) * 100, 1);
  });

  it('keeps every anchor inside the ring box', () => {
    for (const n of [1, 2, 3, 4, 6, 8]) {
      for (const p of ringLabelPlacements(n, opts)) {
        expect(p.leftPct).toBeGreaterThanOrEqual(0);
        expect(p.leftPct).toBeLessThanOrEqual(100);
        expect(p.topPct).toBeGreaterThanOrEqual(0);
        expect(p.topPct).toBeLessThanOrEqual(100);
      }
    }
  });

  it('returns nothing for invalid input', () => {
    expect(ringLabelPlacements(0, opts)).toEqual([]);
    expect(ringLabelPlacements(-2, opts)).toEqual([]);
    expect(ringLabelPlacements(4, { ...opts, viewBox: 0 })).toEqual([]);
  });
});

describe('starfield', () => {
  it('uses ~220 stars for a 1440x900 area at density 1 and scales with area and density', () => {
    expect(starCount(1440, 900)).toBe(220);
    expect(starCount(720, 900)).toBe(110);
    expect(starCount(1440, 900, 2)).toBe(440);
    expect(starCount(10000, 10000)).toBe(900);
    expect(starCount(0, 900)).toBe(0);
    expect(starCount(1440, 900, 0)).toBe(0);
    expect(starCount(Number.NaN, 900)).toBe(0);
  });

  it('creates stars inside the canvas with sane radius and alpha', () => {
    let seed = 7;
    const rand = () => {
      seed = (seed * 16807) % 2147483647;
      return (seed - 1) / 2147483646;
    };
    const stars = createStars(800, 600, 1, rand);
    expect(stars).toHaveLength(starCount(800, 600));
    for (const s of stars) {
      expect(s.x).toBeGreaterThanOrEqual(0);
      expect(s.x).toBeLessThanOrEqual(800);
      expect(s.y).toBeGreaterThanOrEqual(0);
      expect(s.y).toBeLessThanOrEqual(600);
      expect(s.r).toBeGreaterThan(0);
      expect(s.r).toBeLessThan(1.5);
      expect(s.alpha).toBeGreaterThan(0);
      expect(s.alpha).toBeLessThanOrEqual(0.9);
    }
  });
});

describe('shouldShowIntro', () => {
  const now = 1_800_000_000_000;
  const base = { now, lastShownAt: null as number | null, reducedMotion: false, desktop: false };

  it('plays on the first visit in the browser', () => {
    expect(shouldShowIntro(base)).toBe(true);
  });

  it('never plays inside Electron (the desktop app has its own splash) or with reduced motion', () => {
    expect(shouldShowIntro({ ...base, desktop: true })).toBe(false);
    expect(shouldShowIntro({ ...base, reducedMotion: true })).toBe(false);
  });

  it('plays at most once per 12 hours', () => {
    expect(INTRO_INTERVAL_MS).toBe(12 * 60 * 60 * 1000);
    expect(shouldShowIntro({ ...base, lastShownAt: now - 60_000 })).toBe(false);
    expect(shouldShowIntro({ ...base, lastShownAt: now - INTRO_INTERVAL_MS + 1 })).toBe(false);
    expect(shouldShowIntro({ ...base, lastShownAt: now - INTRO_INTERVAL_MS })).toBe(true);
  });

  it('ignores corrupt or future timestamps', () => {
    expect(shouldShowIntro({ ...base, lastShownAt: Number.NaN })).toBe(true);
    expect(shouldShowIntro({ ...base, lastShownAt: now + 60_000 })).toBe(true);
  });
});
