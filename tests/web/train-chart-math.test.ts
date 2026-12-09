import { describe, expect, it } from 'vitest';
import {
  downsample,
  ema,
  extent,
  formatTick,
  linePath,
  linearScale,
  nearestIndex,
  niceDomain,
  stepPath,
} from '../../src/web/components/train/chartMath';

describe('train chart math', () => {
  it('linearScale maps domain to range and handles a zero-width domain', () => {
    const s = linearScale([0, 10], [100, 200]);
    expect(s(0)).toBe(100);
    expect(s(5)).toBe(150);
    expect(s(10)).toBe(200);
    const flat = linearScale([3, 3], [0, 50]);
    expect(flat(3)).toBe(25);
    expect(flat(99)).toBe(25);
  });

  it('niceDomain expands to round numbers with even ticks', () => {
    const d = niceDomain(0.13, 2.87, 5);
    expect(d.min).toBeLessThanOrEqual(0.13);
    expect(d.max).toBeGreaterThanOrEqual(2.87);
    expect(d.ticks[0]).toBe(d.min);
    expect(d.ticks[d.ticks.length - 1]).toBe(d.max);
    for (let i = 1; i < d.ticks.length; i++) {
      expect(d.ticks[i] - d.ticks[i - 1]).toBeCloseTo(d.step, 9);
    }
    const same = niceDomain(5, 5);
    expect(same.min).toBeLessThan(5);
    expect(same.max).toBeGreaterThan(5);
    expect(niceDomain(Number.NaN, 1).ticks).toEqual([0, 0.25, 0.5, 0.75, 1]);
  });

  it('extent ignores null and non-finite values', () => {
    expect(extent([3, null, -1, undefined, Number.NaN, 7])).toEqual([-1, 7]);
    expect(extent([null, undefined])).toBeNull();
  });

  it('linePath breaks segments at null values', () => {
    const id = (v: number) => v;
    expect(linePath([{ x: 0, y: 1 }, { x: 1, y: 2 }, { x: 2, y: null }, { x: 3, y: 4 }], id, id)).toBe('M0 1L1 2M3 4');
    expect(linePath([], id, id)).toBe('');
  });

  it('stepPath draws horizontal then vertical steps', () => {
    const id = (v: number) => v;
    expect(stepPath([{ x: 0, y: 1 }, { x: 2, y: 3 }, { x: 4, y: null }, { x: 5, y: 2 }], id, id)).toBe('M0 1H2V3H5V2');
  });

  it('downsample keeps first and last items', () => {
    const items = Array.from({ length: 101 }, (_, i) => i);
    const out = downsample(items, 11);
    expect(out).toHaveLength(11);
    expect(out[0]).toBe(0);
    expect(out[10]).toBe(100);
    expect(downsample([1, 2, 3], 10)).toEqual([1, 2, 3]);
    expect(downsample([1, 2, 3], 1)).toEqual([3]);
    expect(downsample([1, 2, 3], 0)).toEqual([]);
  });

  it('ema smooths and keeps nulls without resetting', () => {
    const out = ema([10, null, 20], 0.5);
    expect(out).toEqual([10, null, 15]);
  });

  it('nearestIndex finds the closest value in a sorted array', () => {
    expect(nearestIndex([], 3)).toBe(-1);
    expect(nearestIndex([0, 10, 20], 4)).toBe(0);
    expect(nearestIndex([0, 10, 20], 6)).toBe(1);
    expect(nearestIndex([0, 10, 20], 100)).toBe(2);
    expect(nearestIndex([0, 10, 20], -5)).toBe(0);
  });

  it('formatTick produces compact labels', () => {
    expect(formatTick(0)).toBe('0');
    expect(formatTick(12000)).toBe('12k');
    expect(formatTick(1500)).toBe('1.5k');
    expect(formatTick(2_500_000)).toBe('2.5M');
    expect(formatTick(250)).toBe('250');
    expect(formatTick(2.345)).toBe('2.35');
    expect(formatTick(0.00021)).toBe('0.00021');
    expect(formatTick(Number.POSITIVE_INFINITY)).toBe('');
  });
});
