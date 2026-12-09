import type { RunRequirements } from '../../../shared/reinforce';
import type { OllamaClient } from '../../ollama/types';
import { abortError, asObject, callModelJson, isAbortLike } from '../llm';
import { clip } from './util';

/** §20: 3–10 short, testable requirements derived from the goal (judge model; fallback: the goal's sentences). */

export const MAX_REQUIREMENTS = 10;
export const MIN_REQUIREMENTS = 3;
export const MAX_REQUIREMENT_CHARS = 200;

const SCHEMA: Record<string, unknown> = {
  type: 'object',
  properties: { requirements: { type: 'array', items: { type: 'string' }, minItems: MIN_REQUIREMENTS, maxItems: MAX_REQUIREMENTS } },
  required: ['requirements'],
};

const SYSTEM = [
  'You turn a software goal into a short checklist of TESTABLE requirements.',
  `Write ${MIN_REQUIREMENTS} to ${MAX_REQUIREMENTS} requirements. Each one: one short sentence (at most ${MAX_REQUIREMENT_CHARS} characters) that a reviewer can check by reading the code or running it, e.g. "Adding two numbers prints their sum" or "Invalid input shows an error message instead of crashing".`,
  'Only what the goal and the success criteria ask for — no extra features, no duplicates, no vague wishes ("good code", "nice UI").',
  'Reply with ONLY JSON: {"requirements": ["...", "..."]}',
].join('\n');

function shortSentence(text: string): string {
  const t = text
    .replace(/^\s*(?:[-*•]|\d{1,3}[.)]|\[[ xX]?\])\s+/, '')
    .replace(/\s+/g, ' ')
    .trim();
  if (t.length <= MAX_REQUIREMENT_CHARS) return t;
  const cut = t.slice(0, MAX_REQUIREMENT_CHARS - 1);
  const space = cut.lastIndexOf(' ');
  return `${(space > MAX_REQUIREMENT_CHARS * 0.6 ? cut.slice(0, space) : cut).trim()}…`;
}

function dedupe(items: readonly string[]): string[] {
  const seen = new Set<string>();
  const out: string[] = [];
  for (const raw of items) {
    const t = shortSentence(raw);
    const key = t.toLowerCase().replace(/[^a-z0-9]+/g, ' ').trim();
    if (!t || t.length < 4 || !key || seen.has(key)) continue;
    seen.add(key);
    out.push(t);
  }
  return out;
}

function validate(value: unknown): string[] {
  const o = asObject(value);
  const raw = Array.isArray(o.requirements) ? o.requirements.filter((x): x is string => typeof x === 'string') : [];
  const items = dedupe(raw).slice(0, MAX_REQUIREMENTS);
  if (items.length < MIN_REQUIREMENTS) {
    throw new Error(`give ${MIN_REQUIREMENTS} to ${MAX_REQUIREMENTS} distinct requirements in "requirements" (got ${items.length})`);
  }
  return items;
}

/** The goal's sentences / bullets (bullet markers and markdown headings dropped, no duplicates), at most 10. */
export function splitGoal(goal: string): string[] {
  const parts = goal
    .split(/(?<=[.!?])\s+|\n+/)
    .map((t) => t.trim())
    .filter((t) => t.length > 3 && !/^#+\s/.test(t));
  return dedupe(parts).slice(0, MAX_REQUIREMENTS);
}

export async function deriveRequirementsImpl(input: {
  goal: string;
  successCriteria: string;
  ollama: OllamaClient | null;
  model: string;
  keepAlive?: string | null;
  signal?: AbortSignal;
  basis: string;
  at: () => number;
}): Promise<RunRequirements> {
  const toItems = (texts: readonly string[]) => texts.map((text, i) => ({ id: `r${i + 1}`, text }));
  const model = input.model?.trim() ?? '';
  if (input.ollama && model && input.goal.trim()) {
    try {
      const items = await callModelJson<string[]>({
        ollama: input.ollama,
        model,
        system: SYSTEM,
        user: `# Goal\n${clip(input.goal, 6000)}\n\n# Success criteria\n${clip(input.successCriteria, 3000) || '(none given)'}`,
        schema: SCHEMA,
        validate,
        signal: input.signal,
        keepAlive: input.keepAlive,
        temperature: 0.2,
        maxAttempts: 2,
        numPredict: 1500,
      });
      return { basis: input.basis, items: toItems(items), at: input.at(), model };
    } catch (err) {
      if (input.signal?.aborted || isAbortLike(err)) throw abortError();
      // unusable answer → the goal's own sentences
    }
  }
  if (input.signal?.aborted) throw abortError();
  return { basis: input.basis, items: toItems(splitGoal(input.goal)), at: input.at(), model: null };
}
