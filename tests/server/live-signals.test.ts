import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import type { SignalSummaryEntry } from '../../src/shared/reinforce';
import {
  MAX_SIGNAL_SUMMARY_ENTRIES,
  describeSignalDiff,
  formatSignalSummary,
  formatSignalSummaryInline,
  normalizeSignalSummary,
  parseSignalWeight,
} from '../../src/shared/reinforceSignals';
import { deriveSignalSummaryFromCode, parseSignalSummary, readVersionSignalSummary } from '../../src/server/reinforce/live/signals';
import { clampRewardDelay, decisionExplanationOf } from '../../src/server/reinforce/live/harness';
import { explainedNotes, explainedPolicySource } from './live-explained-fixtures';

/** Signal summaries (SPEC-PHASE3.md §12.2): fenced-block parsing, code derivation, plain-language diffs. */

let tmp: string;
beforeAll(() => {
  tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'lc-live-signals-'));
});
afterAll(() => {
  fs.rmSync(tmp, { recursive: true, force: true, maxRetries: 20, retryDelay: 100 });
});

const EDGE: SignalSummaryEntry = { name: 'edge_pct', role: 'entry filter: only above 3%', weight: 0.6 };
const MOMENTUM: SignalSummaryEntry = { name: 'momentum', role: 'direction confirmation', weight: 0.3 };
const BOOK: SignalSummaryEntry = { name: 'book_imbalance', role: 'sizing', weight: 0.1 };

describe('parseSignalSummary', () => {
  it('reads a fenced JSON array (the last block wins, other fences are ignored)', () => {
    const text = [
      'Some report text.',
      '```python',
      'SIGNAL_WEIGHTS = {"ignored": 1}',
      '```',
      '```signals',
      '[{"name": "old", "role": "x", "weight": 1}]',
      '```',
      'Updated after the replay:',
      '```signals',
      '[',
      '  {"name": "edge_pct", "role": "entry filter: only above 3%", "weight": 0.6},',
      '  {"name": "momentum", "role": "direction confirmation", "weight": 0.3},',
      '  {"name": "edge_pct", "role": "duplicate", "weight": 9},',
      '  {"name": "threshold_pct", "role": "threshold"}',
      ']',
      '```',
      'Done.',
    ].join('\n');
    expect(parseSignalSummary(text)).toEqual([EDGE, MOMENTUM, { name: 'threshold_pct', role: 'threshold', weight: null }]);
  });

  it('reads bullet lines with roles and optional weights in several spellings', () => {
    const text = [
      '```signals',
      '- edge_pct — entry filter: only above 3% (0.6)',
      '* momentum – direction confirmation (weight 0.3)',
      '1. `book_imbalance` - sizing (w=0.1)',
      '- regime: trend vs chop [weight: 0.05]',
      '- streak',
      '- volume_spike — spike filter, weight: 20%',
      '',
      '```',
    ].join('\n');
    expect(parseSignalSummary(text)).toEqual([
      EDGE,
      MOMENTUM,
      BOOK,
      { name: 'regime', role: 'trend vs chop', weight: 0.05 },
      { name: 'streak', role: '', weight: null },
      { name: 'volume_spike', role: 'spike filter', weight: 0.2 },
    ]);
  });

  it('tolerates relaxed JSON, a wrapping object, CRLF and ~~~ fences', () => {
    const relaxed = '~~~signals\r\n{ signals: [ { name: "edge_pct", role: \'entry filter: only above 3%\', weight: 0.6, }, ] }\r\n~~~\r\n';
    expect(parseSignalSummary(relaxed)).toEqual([EDGE]);
    const map = '```signals\n{"edge_pct": 0.6, "momentum": {"role": "direction confirmation", "weight": 0.3}}\n```';
    expect(parseSignalSummary(map)).toEqual([{ ...EDGE, role: '' }, MOMENTUM]);
  });

  it('falls back to a "Signals" heading (list items only) and returns null when nothing is there', () => {
    const notes = '# Approach: momentum\n\nText.\n\n## Signals\nThe policy looks at these values.\n- edge_pct — entry filter: only above 3% (0.6)\n- momentum — direction confirmation (0.3).\n\n## Results\n- replay 0.4';
    expect(parseSignalSummary(notes)).toEqual([EDGE, MOMENTUM]);
    expect(parseSignalSummary('# Approach: x\n\n## Signals\nMomentum matters most.\nNothing else does.\n')).toBeNull();
    expect(parseSignalSummary('# Approach: x\n\nNo signals here.')).toBeNull();
    expect(parseSignalSummary('```signals\n\n```')).toBeNull();
    expect(parseSignalSummary('')).toBeNull();
  });

  it('caps at 30 entries', () => {
    const many = Array.from({ length: 40 }, (_, i) => `- s${i} — role (${i})`).join('\n');
    const parsed = parseSignalSummary(`\`\`\`signals\n${many}\n\`\`\``)!;
    expect(parsed).toHaveLength(MAX_SIGNAL_SUMMARY_ENTRIES);
    expect(parsed[0]).toEqual({ name: 's0', role: 'role', weight: 0 });
  });
});

describe('deriveSignalSummaryFromCode', () => {
  it('derives weights (largest magnitude first) and thresholds from Python dicts with comments as roles', () => {
    const derived = deriveSignalSummaryFromCode(explainedPolicySource('python'));
    expect(derived).toEqual([
      { name: 'rise', role: 'last change of the value', weight: 0.7 },
      { name: 'streak', role: 'consecutive rises', weight: 0.3 },
      { name: 'min_rise', role: 'entry filter', weight: null },
    ]);
  });

  it('derives from JavaScript objects, typed Python dicts, dict() calls and nested values', () => {
    expect(deriveSignalSummaryFromCode(explainedPolicySource('node'))).toEqual([
      { name: 'rise', role: 'last change of the value', weight: 0.7 },
      { name: 'streak', role: 'consecutive rises', weight: 0.3 },
      { name: 'min_rise', role: 'entry filter', weight: null },
    ]);
    const python = [
      'import os',
      'SIGNAL_WEIGHTS: dict[str, float] = {',
      '    # edge over the ask price',
      '    "edge_pct": -0.9,',
      "    'momentum': 0.25,  # last 3 ticks",
      '    "book": {"imbalance": 0.05, "depth": 0.02},',
      '    "computed": 0.5 * 2,',
      '}',
      'THRESHOLDS = dict(edge_pct=3.0, min_depth=1_000)',
      'def act(o): return {"a": 1}',
    ].join('\n');
    expect(deriveSignalSummaryFromCode(python)).toEqual([
      { name: 'edge_pct', role: 'edge over the ask price; threshold 3', weight: -0.9 },
      { name: 'momentum', role: 'last 3 ticks', weight: 0.25 },
      { name: 'book.imbalance', role: 'weight in the decision score', weight: 0.05 },
      { name: 'book.depth', role: 'weight in the decision score', weight: 0.02 },
      { name: 'computed', role: 'weight in the decision score', weight: null },
      { name: 'min_depth', role: 'threshold 1000', weight: null },
    ]);
  });

  it('returns null without SIGNAL_WEIGHTS / THRESHOLDS and ignores look-alikes', () => {
    expect(deriveSignalSummaryFromCode('class Policy:\n    def act(self, o):\n        return {"direction": "up"}\n')).toBeNull();
    expect(deriveSignalSummaryFromCode('const MY_WEIGHTS_TABLE = { a: 1 };\nconst weights = { b: 2 };')).toBeNull();
    expect(deriveSignalSummaryFromCode('')).toBeNull();
    expect(deriveSignalSummaryFromCode('SIGNAL_WEIGHTS = {')).toBeNull();
  });
});

describe('readVersionSignalSummary', () => {
  it('prefers the NOTES.md block, derives from the policy file otherwise, null for nothing', () => {
    const withNotes = path.join(tmp, 'v1');
    fs.mkdirSync(withNotes, { recursive: true });
    fs.writeFileSync(path.join(withNotes, 'policy.py'), explainedPolicySource('python'));
    fs.writeFileSync(path.join(withNotes, 'NOTES.md'), explainedNotes());
    expect(readVersionSignalSummary(withNotes)).toEqual([
      { name: 'rise', role: 'last change of the value', weight: 0.7 },
      { name: 'streak', role: 'consecutive rises', weight: 0.3 },
      { name: 'min_rise', role: 'entry threshold', weight: null },
    ]);

    const codeOnly = path.join(tmp, 'v2');
    fs.mkdirSync(codeOnly, { recursive: true });
    fs.writeFileSync(path.join(codeOnly, 'notes.md'), '# Approach: momentum\n\nNo block yet.\n');
    fs.writeFileSync(path.join(codeOnly, 'policy.mjs'), explainedPolicySource('node'));
    expect(readVersionSignalSummary(codeOnly)!.map((e) => e.name)).toEqual(['rise', 'streak', 'min_rise']);

    const helper = path.join(tmp, 'v3');
    fs.mkdirSync(helper, { recursive: true });
    fs.writeFileSync(path.join(helper, 'policy.py'), 'from features import SIGNAL_WEIGHTS\nclass Policy:\n    def act(self, o): return {}\n');
    fs.writeFileSync(path.join(helper, 'features.py'), 'SIGNAL_WEIGHTS = {"twap_pct": 1.0}  # settlement estimate\n');
    expect(readVersionSignalSummary(helper)).toEqual([{ name: 'twap_pct', role: 'settlement estimate', weight: 1 }]);

    const empty = path.join(tmp, 'v4');
    fs.mkdirSync(empty, { recursive: true });
    fs.writeFileSync(path.join(empty, 'policy.py'), 'class Policy:\n    def act(self, o): return {}\n');
    expect(readVersionSignalSummary(empty)).toBeNull();
    expect(readVersionSignalSummary(path.join(tmp, 'missing'))).toBeNull();
  });
});

describe('describeSignalDiff', () => {
  it('is empty when equal or both null, and explains a first / lost summary', () => {
    expect(describeSignalDiff(null, null)).toEqual([]);
    expect(describeSignalDiff([], null)).toEqual([]);
    expect(describeSignalDiff([EDGE, MOMENTUM], [{ ...EDGE }, { ...MOMENTUM, role: 'Direction confirmation.' }])).toEqual([]);
    expect(describeSignalDiff(null, [EDGE, MOMENTUM])).toEqual([
      'Reports its signals for the first time: edge_pct (entry filter: only above 3%, weight 0.6) and momentum (direction confirmation, weight 0.3).',
    ]);
    expect(describeSignalDiff([EDGE], null)).toEqual(['No signal summary for this version (the previous one traded on edge_pct).']);
  });

  it('names added, dropped, re-weighted and role-changed signals and a new most important signal', () => {
    const next: SignalSummaryEntry[] = [
      { ...MOMENTUM, weight: 0.5 },
      { ...EDGE, role: 'entry filter: only above 4%', weight: 0.4 },
      { name: 'regime', role: 'trend vs chop', weight: 0.1 },
    ];
    expect(describeSignalDiff([EDGE, MOMENTUM, BOOK], next)).toEqual([
      'Added regime (trend vs chop, weight 0.1).',
      'Dropped book_imbalance.',
      'Re-weighted momentum 0.3 → 0.5 and edge_pct 0.6 → 0.4.',
      'edge_pct is now "entry filter: only above 4%" (was "entry filter: only above 3%").',
      'Most important signal is now momentum (was edge_pct).',
    ]);
    expect(describeSignalDiff([EDGE, MOMENTUM], [{ ...EDGE, weight: null }, MOMENTUM])).toEqual(['Re-weighted edge_pct 0.6 → no weight.']);
    expect(describeSignalDiff([EDGE, MOMENTUM, BOOK], [EDGE, BOOK, MOMENTUM])).toEqual([
      'Order of importance changed: edge_pct, book_imbalance, momentum (was edge_pct, momentum, book_imbalance).',
    ]);
  });
});

describe('formatSignalSummary / normalizeSignalSummary', () => {
  it('formats a list that parses back to the same entries', () => {
    const text = formatSignalSummary([EDGE, MOMENTUM, { name: 'streak', role: '', weight: null }, { name: 'x', role: 'no weight', weight: null }]);
    expect(text).toBe('- edge_pct — entry filter: only above 3% (0.6)\n- momentum — direction confirmation (0.3)\n- streak\n- x — no weight');
    expect(parseSignalSummary(`\`\`\`signals\n${text}\n\`\`\``)).toEqual([EDGE, MOMENTUM, { name: 'streak', role: '', weight: null }, { name: 'x', role: 'no weight', weight: null }]);
    expect(formatSignalSummary([])).toBe('');
    expect(formatSignalSummaryInline([EDGE, MOMENTUM, BOOK, { name: 'd', role: '', weight: null }], 2)).toBe('edge_pct (0.6), momentum (0.3) +2 more');
  });

  it('normalizes tuples, plain names, maps and drops junk', () => {
    expect(normalizeSignalSummary([['a', 'role a', '0.5'], 'b', { signal: 'c', importance: 2 }, 42, null, { role: 'no name' }])).toEqual([
      { name: 'a', role: 'role a', weight: 0.5 },
      { name: 'b', role: '', weight: null },
      { name: 'c', role: '', weight: 2 },
    ]);
    expect(normalizeSignalSummary({ a: 1, b: 'a role', c: { role: 'r', weight: '30%' } })).toEqual([
      { name: 'a', role: '', weight: 1 },
      { name: 'b', role: 'a role', weight: null },
      { name: 'c', role: 'r', weight: 0.3 },
    ]);
    expect(normalizeSignalSummary('nope')).toBeNull();
    expect(normalizeSignalSummary([])).toBeNull();
    expect(parseSignalWeight('w=0.25')).toBe(0.25);
    expect(parseSignalWeight(Number.NaN)).toBeNull();
  });
});

describe('harness decision explanation helpers', () => {
  it('lifts reasoning / signals / traded from the message or the action and sanitizes them', () => {
    expect(decisionExplanationOf({ type: 'action', action: { direction: 'up' } })).toEqual({ reasoning: null, signals: null, traded: false });
    expect(
      decisionExplanationOf({
        type: 'action',
        action: { direction: 'up', reasoning: 'inner', traded: 'yes' },
        reasoning: '  Up edge   4.2%  clears\nthe threshold ',
        signals: { edge_pct: 4.2, momentum: 'up', ok: true, nested: { x: 1 }, list: [1], nan: Number.NaN, empty: '   ' },
        traded: true,
      }),
    ).toEqual({ reasoning: 'Up edge 4.2% clears the threshold', signals: { edge_pct: 4.2, momentum: 'up', ok: true }, traded: true });
    expect(decisionExplanationOf({ type: 'action', action: { direction: 'up', reasoning: 'inner', signals: { a: 1 }, traded: 1 } })).toEqual({
      reasoning: 'inner',
      signals: { a: 1 },
      traded: true,
    });
    const long = decisionExplanationOf({ type: 'action', action: null, reasoning: 'x'.repeat(900), signals: Object.fromEntries(Array.from({ length: 50 }, (_, i) => [`s${i}`, i])) });
    expect(long.reasoning).toHaveLength(500);
    expect(Object.keys(long.signals!)).toHaveLength(40);
  });

  it('clamps declared reward delays into 1–5000', () => {
    expect(clampRewardDelay(7)).toBe(7);
    expect(clampRewardDelay('12')).toBe(12);
    expect(clampRewardDelay(0)).toBe(1);
    expect(clampRewardDelay(99_999)).toBe(5000);
    expect(clampRewardDelay(2.6)).toBe(3);
    expect(clampRewardDelay(null)).toBeNull();
    expect(clampRewardDelay('auto')).toBeNull();
  });
});
