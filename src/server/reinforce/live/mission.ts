import type { BaseFact, LiveConfig } from '../../../shared/reinforce';
import { pathsWithValue, valueAtPath } from './base';
import type { OllamaClient } from '../../ollama/types';
import { ModelJsonError, asObject, asTextList, callModelJson, isAbortLike } from '../llm';
import { collectDerivationContext, compactSample, rewardSentences, type DerivationContext } from './ruleDerivation';

/**
 * SPEC-PHASE3.md §18 — the MISSION of a LIVE run: the standing brief every policy version, every builder and the
 * operator work from ("each 5-minute round you may open at most ONE position — buy Up or Down, or skip the round;
 * wait for the moment…"). The run drafts it at setup from the objective, the user's words, the project docs and
 * sample observations; the user edits it freely (a HOT config field). Two numbers come with it: the length of one
 * episode (a market round) and how many positions a policy may open per episode — the setup checks and the harness'
 * live order cap use them.
 */

export const MISSION_LIMITS = {
  maxMissionChars: 4000,
  maxPresets: 6,
  maxPresetChars: 300,
  maxEntries: 50,
  maxEpisodeSeconds: 7 * 24 * 3600,
  maxFacts: 10,
  maxFactChars: 300,
  maxSourceChars: 200,
  /** facts-related excerpt of one document */
  maxFactDocChars: 12 * 1024,
} as const;

export interface MissionDraft {
  mission: string;
  episodeSeconds: number | null;
  maxEntriesPerEpisode: number | null;
  /** named things to look for, e.g. "early_momentum: …" (they end up in the mission text too) */
  presets: string[];
  /** §19: facts about the environment, each with its source and whether the docs / data confirm it */
  facts: BaseFact[];
  /** the model that answered (null = the default mission) */
  model: string | null;
  /** why the model was not used (null when it answered) */
  problem: string | null;
}

export interface DeriveMissionInput {
  objective: string;
  /** the user's own words (draft text, run chat) */
  userText: string;
  workspace: string;
  feedSamples?: unknown[];
  ollama: OllamaClient | null;
  /** '' → default mission only */
  model: string;
  signal?: AbortSignal;
  keepAlive?: string | null;
  /** §15.1 ENVIRONMENT.md summary, when the interface exists */
  environmentNotes?: string | null;
  /** §19.1: the mission the user wrote — kept word for word; the model only fills in the numbers and the facts */
  existingMission?: string | null;
  context?: DerivationContext | null;
  /** §21.2: the findings the run measured from the history and its own rounds — the presets must follow them */
  evidence?: readonly string[] | null;
}

export const DERIVE_MISSION_SCHEMA = {
  type: 'object',
  properties: {
    mission: { type: 'string' },
    episodeSeconds: { type: ['number', 'null'] },
    maxEntriesPerEpisode: { type: ['integer', 'null'] },
    presets: { type: 'array', items: { type: 'string' }, maxItems: MISSION_LIMITS.maxPresets },
    facts: {
      type: 'array',
      maxItems: MISSION_LIMITS.maxFacts,
      items: { type: 'object', properties: { text: { type: 'string' }, source: { type: 'string' } }, required: ['text', 'source'] },
    },
  },
  required: ['mission', 'episodeSeconds', 'maxEntriesPerEpisode', 'presets', 'facts'],
} as const;

function clip(text: string, max: number): string {
  const t = text.trim();
  return t.length <= max ? t : `${t.slice(0, max - 1).trimEnd()}…`;
}

/** A positive finite number (else null). */
function positive(value: unknown, max: number): number | null {
  return typeof value === 'number' && Number.isFinite(value) && value > 0 ? Math.min(value, max) : null;
}

/** Paragraphs that state how the environment works: rounds, timing, settlement, limits, fees, order rules. */
const FACT_WORDS =
  /\b(?:round|episode|settle|settlement|resolv|expir|minute|second|interval|every|window|deadline|limit|minimum|maximum|min\b|max\b|fee|spread|delay|fill|tick|order|stake|cash|budget|start|end|twap|price|payout|share|reject|constraint|rule)/i;

/** §19: the parts of a document that state facts about the environment (the head when none match). */
export function factsExcerpt(text: string, maxChars: number = MISSION_LIMITS.maxFactDocChars): string {
  const clean = text.replace(/^\uFEFF/, '').replace(/\r\n?/g, '\n');
  const paragraphs = clean.split(/\n{2,}/).map((p) => p.trim()).filter(Boolean);
  const picked: string[] = [];
  let size = 0;
  for (const p of paragraphs) {
    if (!FACT_WORDS.test(p)) continue;
    const part = p.length > 2500 ? `${p.slice(0, 2499)}…` : p;
    if (size + part.length + 2 > maxChars) break;
    picked.push(part);
    size += part.length + 2;
  }
  return picked.length ? picked.join('\n\n') : clean.slice(0, Math.min(3000, maxChars)).trim();
}

function slug(text: string, used: Set<string>, index: number): string {
  const base =
    text
      .toLowerCase()
      .replace(/[^a-z0-9]+/g, '_')
      .replace(/^_+|_+$/g, '')
      .split('_')
      .slice(0, 4)
      .join('_') || `fact_${index + 1}`;
  let id = base;
  for (let n = 2; used.has(id); n++) id = `${base}_${n}`;
  used.add(id);
  return id;
}

const NUMBER_RE = /\d+(?:[.,]\d+)?/g;
const PATH_RE = /\b([A-Za-z_][\w]*(?:\.[A-Za-z_\d][\w]*)+)\b/g;

/**
 * §19: turns the model's facts into BaseFacts and CHECKS them — a fact is "verified" when its source names a
 * document the run read and every number in the fact appears in that document, or when its source names an
 * observation field that exists (a primitive value becomes the fact's evidence, re-checked against live data). The
 * round length is looked up in the observations itself ("config.roundSec = 300"). Unverified facts stay, marked.
 */
export function checkFacts(
  raw: readonly { text: string; source: string }[],
  context: DerivationContext,
  samples: readonly unknown[],
  episodeSeconds: number | null,
): BaseFact[] {
  const used = new Set<string>();
  const sample = samples[0];
  const facts: BaseFact[] = [];
  const docFor = (source: string) => {
    const low = source.toLowerCase();
    return context.docs.find((d) => low.includes(d.file.toLowerCase()) || low.includes((d.file.split('/').pop() ?? d.file).toLowerCase())) ?? null;
  };
  for (const [i, item] of raw.entries()) {
    const text = clip(item.text, MISSION_LIMITS.maxFactChars);
    const source = clip(item.source || 'the model', MISSION_LIMITS.maxSourceChars);
    if (text.length < 8) continue;
    let verified = false;
    let evidencePath: string | null = null;
    let evidenceValue: number | string | boolean | null = null;
    const doc = docFor(source);
    if (doc) {
      const numbers = text.match(NUMBER_RE) ?? [];
      verified = numbers.every((n) => doc.excerpt.includes(n));
    }
    if (!verified && sample !== undefined) {
      // dotted paths anywhere in the source, and the (maybe top-level) field right after "observation"
      const candidates = [...source.matchAll(PATH_RE)].map((m) => m[1]);
      const named = /observation(?:\s+field)?\s*[:\s]\s*`?([A-Za-z_][\w.]*)/i.exec(source);
      if (named) candidates.unshift(named[1].replace(/\.+$/, ''));
      for (const candidate of candidates) {
        const v = valueAtPath(sample, candidate);
        if (v === undefined) continue;
        verified = true;
        if (v === null || typeof v !== 'object') {
          evidencePath = candidate;
          evidenceValue = v as number | string | boolean | null;
        }
        break;
      }
    }
    facts.push({ id: slug(text, used, i), text, source, verified, evidencePath, evidenceValue });
    if (facts.length >= MISSION_LIMITS.maxFacts) break;
  }
  // the round length, looked up in the data
  if (episodeSeconds && sample !== undefined) {
    const found = pathsWithValue(sample, episodeSeconds)[0];
    if (found) {
      const minutes = episodeSeconds % 60 === 0 ? ` (${episodeSeconds / 60} minute${episodeSeconds === 60 ? '' : 's'})` : '';
      const existing = facts.find((f) => f.text.includes(String(episodeSeconds)) || (minutes && f.text.toLowerCase().includes(`${episodeSeconds / 60} minute`)));
      const evidence = `observation: ${found.path} = ${found.value}`;
      if (existing) {
        existing.verified = true;
        existing.evidencePath = found.path;
        existing.evidenceValue = found.value;
        if (!existing.source.includes(found.path)) existing.source = clip(`${existing.source}; ${evidence}`, MISSION_LIMITS.maxSourceChars);
      } else {
        facts.unshift({
          id: slug('round length', used, 0),
          text: `One round lasts ${episodeSeconds} s${minutes}.`,
          source: evidence,
          verified: true,
          evidencePath: found.path,
          evidenceValue: found.value,
        });
        if (facts.length > MISSION_LIMITS.maxFacts) facts.pop();
      }
    }
  }
  return facts;
}

/** The mission when no model answered: the objective plus the discipline every live policy needs. */
export function defaultMission(objective: string): string {
  return [
    `Goal: ${clip(objective, 600)}`,
    'You decide on every observation, but you ACT rarely: take an action (a move, a request, a change) only when your rules clearly say so — waiting and skipping are normal.',
    'Keep track of what you already did and what is still pending; never repeat an action for the same opportunity, never exceed the budget or the limits the environment documents, never act while an earlier action is still pending.',
    'Keep what you look for as named presets in params.json (thresholds, timing window, size) so every improvement cycle can tune them.',
    'Learn from the outcome of each action once it is known.',
  ].join('\n');
}

export function buildMissionPrompt(input: {
  objective: string;
  userText: string;
  context: DerivationContext;
  feedSamples: unknown[];
  environmentNotes?: string | null;
  existingMission?: string | null;
  evidence?: readonly string[] | null;
}): { system: string; user: string } {
  const evidence = (input.evidence ?? []).map((f) => f.trim()).filter(Boolean).slice(0, 12);
  const system = [
    'You write the MISSION of a live reinforcement-learning run: the standing brief that every policy version must follow and every builder reads first. The policy runs on every observation (often every second), so the mission must say how rarely it may really act.',
    'Reply with JSON only: {"mission": "...", "episodeSeconds": number or null, "maxEntriesPerEpisode": integer or null, "presets": ["name: what to look for", ...]}.',
    '"mission": plain second person ("You …"), 6–12 short lines, no markdown headings. Cover:',
    '- what ONE decision is and how often a real action is allowed. Examples from different kinds of runs: a betting market — "Each 5-minute round (300 s) you may open at most ONE position: buy Up or buy Down — or skip the round."; a game — "Each match you choose one opening and play it out."; a controller — "Every 10 s you may change the setpoint by at most 1 step."; a web task — "Each run you visit at most 20 pages." Use the episodes the material describes (rounds, matches, days, requests …) — never invent a market when the project is not one;',
    '- WHEN to act: watch the episode as it unfolds and act only when the signals clear the thresholds — waiting, and skipping a whole episode, are normal; never act just because a new observation arrived;',
    '- what to look for, and in which part of the episode (e.g. the first minute, the middle, the last 30 s) — kept as named presets in params.json that improvement cycles tune;',
    '- how the episode ends and how the outcome becomes known (settlement), so the policy learns from each outcome;',
    '- the constraints the environment documents: budgets, rate limits, pending actions, minimum sizes, timing windows;',
    '- how a change is judged: change one thing at a time and let it run for several episodes before deciding it works;',
    '- the tools it needs: when the observations carry images (screenshots, charts, camera frames), say that the policy must read them with a vision-capable model.',
    '"episodeSeconds": the length of one episode in seconds (e.g. 300 for a 5-minute round); null when the data has no episodes.',
    '"maxEntriesPerEpisode": how many actions (positions, orders, moves, requests) may be STARTED per episode — usually 1 for a betting round; null when the task acts on every step by design (e.g. a controller) or has no episodes.',
    '"presets": 2–5 entries "name: what to look for and when", e.g. "early_trend: from 60 s on, the TWAP is ≥ 0.05% away from the start and the price of that side is below 70¢".',
    ...(evidence.length
      ? [
          'THRESHOLDS ARE RELATIVE: the section "What the data says" holds what the run measured. Build the presets on it and phrase every threshold as an EDGE (estimated win probability minus the price), a percentile or a z-score of the signal, and the timing as a fraction of the episode — never as an absolute number of the signal (not "chg_pct > 0.02" but "the calibrated edge of the chg_pct side is ≥ min_edge from 50 % of the round on"). Quote the measured numbers in the mission so the policy knows why.',
        ]
      : []),
    '"facts": 3–8 facts about HOW THE ENVIRONMENT WORKS that the mission relies on — the round / episode length, when and how the outcome is settled, order rules (minimum size, fill delay, fees), what ends a round — each {"text": one plain sentence, "source": the document file name it comes from (e.g. "docs/GUIDE.md") or the observation field that shows it (e.g. "observation config.roundSec")}. Copy numbers exactly as the source states them.',
    'Only name fields, endpoints and rules that appear in the material below — never invent them.',
  ].join('\n');
  const parts: string[] = [`# Objective\n${clip(input.objective, 3000)}`];
  const said = rewardSentences(input.userText, 2000);
  if (input.userText.trim()) parts.push(`# What the user said\n${clip(said || input.userText, 2000)}`);
  if (input.existingMission?.trim()) {
    parts.push(
      `# The mission the user wrote (return it word for word as "mission"; look up the round length, the entry limit and the facts it relies on)\n${clip(input.existingMission, 4000)}`,
    );
  }
  if (input.environmentNotes?.trim()) parts.push(`# Environment notes (ENVIRONMENT.md)\n${clip(input.environmentNotes, 2500)}`);
  if (evidence.length) parts.push(`# What the data says (measured by the run from the history and its own rounds)\n${evidence.map((f) => `- ${clip(f, 300)}`).join('\n')}`);
  for (const doc of input.context.docs) parts.push(`# ${doc.file} (excerpt — cite this file name as a source)\n${doc.excerpt}`);
  if (input.context.endpoints.length) parts.push(`# API endpoints found\n${input.context.endpoints.join(', ')}`);
  if (input.feedSamples.length) {
    parts.push(`# Sample observations (as the feed delivers them)\n${input.feedSamples.slice(0, 3).map((s) => `- ${compactSample(s)}`).join('\n')}`);
  }
  return { system, user: parts.join('\n\n') };
}

function parseMission(value: unknown): Omit<MissionDraft, 'model' | 'problem'> & { rawFacts: { text: string; source: string }[] } {
  const obj = asObject(value);
  const mission = typeof obj.mission === 'string' ? obj.mission.trim() : '';
  if (mission.length < 40) throw new Error('"mission" must be a brief of several lines');
  const presets = asTextList(obj.presets, MISSION_LIMITS.maxPresets, MISSION_LIMITS.maxPresetChars);
  const entries = positive(obj.maxEntriesPerEpisode, MISSION_LIMITS.maxEntries);
  return {
    mission: clip(mission, MISSION_LIMITS.maxMissionChars),
    episodeSeconds: positive(obj.episodeSeconds, MISSION_LIMITS.maxEpisodeSeconds),
    maxEntriesPerEpisode: entries === null ? null : Math.max(1, Math.round(entries)),
    presets,
    facts: [],
    rawFacts: Array.isArray(obj.facts)
      ? obj.facts
          .filter((x): x is Record<string, unknown> => !!x && typeof x === 'object' && !Array.isArray(x))
          .map((x) => ({ text: typeof x.text === 'string' ? x.text : '', source: typeof x.source === 'string' ? x.source : '' }))
          .filter((x) => x.text.trim())
      : [],
  };
}

/**
 * One judge-model call → the mission, the episode length and the entry limit. Without a model, or when it does not
 * answer usable JSON, the default mission comes back with the problem noted (never throws, except on abort).
 */
export async function deriveMission(input: DeriveMissionInput): Promise<MissionDraft> {
  const objective = input.objective.trim() || input.userText.trim();
  const defaults = (problem: string): MissionDraft => ({
    mission: defaultMission(objective),
    episodeSeconds: null,
    maxEntriesPerEpisode: null,
    presets: [],
    facts: [],
    model: null,
    problem,
  });
  const model = input.model.trim();
  if (!input.ollama || !model) return defaults(model ? 'no model is available' : 'no judge model is selected');
  const context = input.context ?? (await collectDerivationContext(input.workspace, factsExcerpt));
  const prompt = buildMissionPrompt({
    objective,
    userText: input.userText,
    context,
    feedSamples: (input.feedSamples ?? []).slice(0, 3),
    environmentNotes: input.environmentNotes,
    existingMission: input.existingMission,
    evidence: input.evidence,
  });
  try {
    const result = await callModelJson({
      ollama: input.ollama,
      model,
      system: prompt.system,
      user: prompt.user,
      schema: DERIVE_MISSION_SCHEMA as unknown as Record<string, unknown>,
      keepAlive: input.keepAlive ?? undefined,
      numCtx: 16384,
      temperature: 0.2,
      signal: input.signal,
      validate: parseMission,
    });
    const { rawFacts, ...draft } = result;
    return { ...draft, facts: checkFacts(rawFacts, context, input.feedSamples ?? [], draft.episodeSeconds), model, problem: null };
  } catch (err) {
    if (isAbortLike(err) || input.signal?.aborted) throw err;
    const problem = err instanceof ModelJsonError ? err.message : err instanceof Error ? err.message : String(err);
    return defaults(`the model did not answer usable JSON (${clip(problem, 200)})`);
  }
}

/** "Round length 300 s · at most 1 entry per round" — or '' when neither number is set. */
export function missionLimitsLine(cfg: Pick<LiveConfig, 'episodeSeconds' | 'maxEntriesPerEpisode'>): string {
  const parts: string[] = [];
  if (cfg.episodeSeconds) parts.push(`one round / episode lasts ${cfg.episodeSeconds} s`);
  if (cfg.maxEntriesPerEpisode) parts.push(`at most ${cfg.maxEntriesPerEpisode} ${cfg.maxEntriesPerEpisode === 1 ? 'entry' : 'entries'} (new positions) per round`);
  return parts.join(' · ');
}

/**
 * The live order cap the harness enforces for a champion (§18.3): orders to the environment above
 * 3 × maxEntriesPerEpisode within any episodeSeconds window are blocked. Null without both numbers.
 */
export function liveOrderCap(cfg: Pick<LiveConfig, 'episodeSeconds' | 'maxEntriesPerEpisode'>): { cap: number; windowSeconds: number } | null {
  if (!cfg.episodeSeconds || !cfg.maxEntriesPerEpisode) return null;
  return { cap: Math.max(2, 3 * cfg.maxEntriesPerEpisode), windowSeconds: cfg.episodeSeconds };
}
