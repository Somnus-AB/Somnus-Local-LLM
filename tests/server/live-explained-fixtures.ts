import type { LiveRuntime } from '../../src/server/reinforce/live/paths';

/**
 * Fixtures for decision visibility (SPEC-PHASE3.md §12.1) and rewarder-declared delays (§13.1.6) on the noisy
 * sine-wave toy of live-fixtures.ts: a momentum policy that explains every decision (reasoning + signals + traded,
 * with SIGNAL_WEIGHTS / THRESHOLDS at the top of the file) and a reward module declaring REWARD_DELAY_STEPS.
 */

/** Momentum policy: trades "up" when the value rises by more than THRESHOLDS.min_rise, else holds (traded false). */
export function explainedPolicySource(runtime: LiveRuntime): string {
  if (runtime === 'python') {
    return [
      '# what the policy trades on — one canonical place',
      'SIGNAL_WEIGHTS = {',
      '    "rise": 0.7,        # last change of the value',
      '    "streak": 0.3,      # consecutive rises',
      '}',
      'THRESHOLDS = {"min_rise": 0.05}  # entry filter',
      '',
      '',
      'class Policy:',
      '    def __init__(self, state_dir):',
      '        self.last = None',
      '        self.streak = 0',
      '',
      '    def act(self, observation):',
      '        value = observation["value"]',
      '        rise = 0.0 if self.last is None else value - self.last',
      '        self.last = value',
      '        self.streak = self.streak + 1 if rise > 0 else 0',
      '        signals = {"rise": round(rise, 4), "streak": self.streak, "min_rise": THRESHOLDS["min_rise"], "regime": "up" if rise > 0 else "down", "nested": {"x": 1}, "nan": float("nan")}',
      '        if rise > THRESHOLDS["min_rise"]:',
      '            return {"direction": "up", "reasoning": f"Rise {rise:.3f} clears the {THRESHOLDS[\'min_rise\']} threshold — buying up", "signals": signals, "traded": True}',
      '        return {"direction": "down", "reasoning": f"Rise {rise:.3f} below the {THRESHOLDS[\'min_rise\']} threshold — holding", "signals": signals, "traded": False}',
      '',
    ].join('\n');
  }
  return [
    '// what the policy trades on — one canonical place',
    'export const SIGNAL_WEIGHTS = {',
    '  rise: 0.7, // last change of the value',
    '  streak: 0.3, // consecutive rises',
    '};',
    'export const THRESHOLDS = { min_rise: 0.05 }; // entry filter',
    '',
    'export function createPolicy() {',
    '  let last = null;',
    '  let streak = 0;',
    '  return {',
    '    act(observation) {',
    '      const value = observation.value;',
    '      const rise = last === null ? 0 : value - last;',
    '      last = value;',
    '      streak = rise > 0 ? streak + 1 : 0;',
    "      const signals = { rise: Math.round(rise * 1e4) / 1e4, streak, min_rise: THRESHOLDS.min_rise, regime: rise > 0 ? 'up' : 'down', nested: { x: 1 }, nan: Number.NaN };",
    '      if (rise > THRESHOLDS.min_rise) {',
    "        return { direction: 'up', reasoning: `Rise ${rise.toFixed(3)} clears the ${THRESHOLDS.min_rise} threshold — buying up`, signals, traded: true };",
    '      }',
    "      return { direction: 'down', reasoning: `Rise ${rise.toFixed(3)} below the ${THRESHOLDS.min_rise} threshold — holding`, signals, traded: false };",
    '    },',
    '  };',
    '}',
    '',
  ].join('\n');
}

/** The toy reward (step t vs the last history entry) declaring REWARD_DELAY_STEPS. */
export function delayedRewardSource(runtime: LiveRuntime, delay: number | string): string {
  if (runtime === 'python') {
    return [
      `REWARD_DELAY_STEPS = ${delay}`,
      '',
      '',
      'def reward(history, t):',
      '    step = history[t]',
      '    later = history[-1]',
      '    went_up = later["observation"]["value"] >= step["observation"]["value"]',
      '    action = step.get("action") or {}',
      '    ok = (action.get("direction") == "up") == went_up',
      '    return {"breakdown": {"correct": 1 if ok else 0, "wrong": 0 if ok else 1}}',
      '',
    ].join('\n');
  }
  return [
    `export const REWARD_DELAY_STEPS = ${delay};`,
    '',
    'export function reward(history, t) {',
    '  const step = history[t];',
    '  const later = history[history.length - 1];',
    '  const wentUp = later.observation.value >= step.observation.value;',
    "  const ok = ((step.action && step.action.direction) === 'up') === wentUp;",
    '  return { breakdown: { correct: ok ? 1 : 0, wrong: ok ? 0 : 1 } };',
    '}',
    '',
  ].join('\n');
}

/** NOTES.md of an explained version with a fenced ```signals block. */
export function explainedNotes(): string {
  return [
    '# Approach: explained momentum',
    '',
    'Buys up when the last rise clears a threshold; every decision explains itself.',
    '',
    '## Signals',
    '',
    '```signals',
    '[',
    '  {"name": "rise", "role": "last change of the value", "weight": 0.7},',
    '  {"name": "streak", "role": "consecutive rises", "weight": 0.3},',
    '  {"name": "min_rise", "role": "entry threshold", "weight": null}',
    ']',
    '```',
    '',
  ].join('\n');
}
