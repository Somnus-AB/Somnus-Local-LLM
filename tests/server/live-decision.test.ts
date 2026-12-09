import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { afterEach, describe, expect, it } from 'vitest';
import { decisionSnapshot, MAX_CHECKS, policyChecks, writeDecisionFile, type LiveDecisionRecord } from '../../src/server/reinforce/live/decision';

let tmp: string | null = null;
afterEach(() => {
  if (tmp) fs.rmSync(tmp, { recursive: true, force: true });
  tmp = null;
});

describe('§22.1 decision checklist', () => {
  it('sanitizes the checks a policy returns', () => {
    expect(policyChecks(null)).toBeNull();
    expect(policyChecks({ action: 'HOLD' })).toBeNull();
    expect(policyChecks({ checks: 'x' })).toBeNull();
    const checks = policyChecks({
      checks: [
        { rule: 'Edge ≥ 0.15', ok: false, value: 0.0421234567, need: '≥ 0.15' },
        { name: 'Entry window 60–240 s', pass: true, value: 124 },
        { label: 'Price ≤ 70¢', ok: null, value: { nested: 1 } },
        { ok: true },
        'junk',
        { rule: '   ', ok: true },
        { check: 'Side', ok: true, value: 'Up', need: 0.5 },
      ],
    });
    expect(checks).toEqual([
      { rule: 'Edge ≥ 0.15', ok: false, value: 0.042123, need: '≥ 0.15' },
      { rule: 'Entry window 60–240 s', ok: true, value: 124, need: null },
      { rule: 'Price ≤ 70¢', ok: null, value: null, need: null },
      { rule: 'Side', ok: true, value: 'Up', need: '0.5' },
    ]);
    const many = policyChecks({ checks: Array.from({ length: 40 }, (_, i) => ({ rule: `r${i}`, ok: true })) });
    expect(many).toHaveLength(MAX_CHECKS);
  });

  it('builds a snapshot from a policy decision', () => {
    const snap = decisionSnapshot({
      at: 1000,
      seq: 7,
      version: 23,
      action: { action: 'BUY', side: 'Up', amount: 10, checks: [{ rule: 'Edge ≥ 0.15', ok: true, value: 0.2 }] },
      traded: true,
      reasoning: 'Edge 0.200 ≥ 0.15 — buying Up',
      signals: { edge_pct: 0.2, side: 'Up', deep: { x: 1 } },
      error: null,
    });
    expect(snap).toEqual({
      at: 1000,
      seq: 7,
      version: 23,
      action: 'BUY',
      side: 'Up',
      amount: 10,
      traded: true,
      reasoning: 'Edge 0.200 ≥ 0.15 — buying Up',
      signals: { edge_pct: 0.2, side: 'Up', deep: null },
      checks: [{ rule: 'Edge ≥ 0.15', ok: true, value: 0.2, need: null }],
      error: null,
    });
    expect(decisionSnapshot({ at: 1, seq: 1, version: null, action: null, traded: false, reasoning: null, signals: null, error: 'No policy is running.' })).toMatchObject({
      action: null,
      checks: null,
      error: 'No policy is running.',
    });
  });

  it('writes the decision file (and overwrites it)', () => {
    tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'lc-decision-'));
    const file = path.join(tmp, '.localclaude', 'live', 'decision.json');
    const current = decisionSnapshot({ at: 5, seq: 1, version: 2, action: { action: 'HOLD' }, traded: false, reasoning: 'hold', signals: null, error: null });
    const record: LiveDecisionRecord = { runId: 'r1', title: 'T', updatedAt: 5, mode: 'live', championVersion: 2, episodeSeconds: 300, current, lastTrade: null };
    writeDecisionFile(file, record);
    expect(JSON.parse(fs.readFileSync(file, 'utf8'))).toEqual(record);
    writeDecisionFile(file, { ...record, updatedAt: 6 });
    expect(JSON.parse(fs.readFileSync(file, 'utf8')).updatedAt).toBe(6);
    expect(fs.readdirSync(path.dirname(file))).toEqual(['decision.json']);
  });
});
