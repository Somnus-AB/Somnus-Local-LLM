import fsp from 'node:fs/promises';
import path from 'node:path';
import type { RewardRule } from '../../../shared/reinforce';
import type { OllamaClient } from '../../ollama/types';
import { ModelJsonError, asObject, asText, asTextList, callModelJson, isAbortLike } from '../llm';
import { inspectWorkspace } from '../suggest';
import { RULE_ID_RE } from './config';

/**
 * Self-derived reward rules (SPEC-PHASE3.md §14.1): instead of demanding + / − rules from the user, the run works out
 * "what better means" from the objective, the user's own words, the project's README / docs (the parts that talk
 * about rewards, scores, PnL, wins, losses, errors …), the environment's API surface (endpoints and field names found
 * in docs and code) and a few sample observations — one JSON-format judge-model call. The result is 2–6 rules that
 * each name their measurable source (`definition`), an explanation paragraph and the sources used. Without a usable
 * model the objective-mirroring defaults are returned, so a run never blocks on rules.
 *
 * The same module holds the reward-alignment audit heuristics (§14.1 `rewardAudit`): per-version replay reward vs.
 * the objective's own metric and per-rule contribution statistics → aligned | degenerate | unknown.
 */

export const DERIVATION_LIMITS = {
  /** reward-related excerpt of one document */
  maxDocChars: 12 * 1024,
  maxDocs: 6,
  maxCodeFiles: 40,
  maxFileBytes: 64 * 1024,
  maxEndpoints: 40,
  maxFields: 40,
  maxSamples: 3,
  maxSampleChars: 800,
  minRules: 2,
  maxRules: 6,
  minWeight: 0.5,
  maxWeight: 10,
  maxDescriptionChars: 300,
  maxDefinitionChars: 600,
  maxExplanationChars: 2000,
  maxSources: 30,
} as const;

const REWARD_WORDS =
  /\b(?:reward|scor(?:e|es|ed|ing)|pnl|p&l|profit|loss|losses|win|wins|won|lose|lost|los(?:e|es|ing)|error|errors|fail|failed|failure|success|successful|metric|metrics|equity|balance|fill|filled|settle|settled|settlement|payout|drawdown|accuracy|latency|penalt(?:y|ies)|gain|return|returns|objective|target|kpi)\b/i;

const CODE_EXTENSIONS = new Set(['.ts', '.js', '.mjs', '.cjs', '.py', '.json', '.yaml', '.yml', '.md', '.txt', '.rst']);
const DOC_RE = /^(?:readme[^/]*|docs?\/[^/]+\.(?:md|markdown|txt|rst)|[^/]*\.(?:md|markdown))$/i;
const SKIP_PATH_RE = /(?:^|\/)(?:node_modules|\.git|\.localclaude|dist|build|\.venv|venv|__pycache__|coverage|vendor)(?:\/|$)/i;

/** Dotted names that are programming noise rather than data fields. */
const FIELD_NOISE = new Set([
  'process', 'console', 'math', 'json', 'fs', 'path', 'res', 'req', 'this', 'self', 'os', 'sys', 'np', 'pd', 'module', 'exports', 'e', 'i', 'window',
  'document', 'array', 'object', 'string', 'number', 'promise', 'date', 'err', 'error', 'ctx', 'args', 'opts', 'options', 'cfg', 'config', 'app',
  'router', 'express', 'http', 'https', 'url', 'crypto', 'util', 'util', 'buffer', 'require', 'import', 'export', 'logger', 'log', 'typing',
  'collections', 'datetime', 'time', 'random', 'asyncio', 'aiohttp', 'requests', 'urllib', 'localclaude', 'www', 'github', 'example',
]);
const FILE_EXTENSION_TAIL = /\.(?:js|mjs|cjs|ts|tsx|jsx|py|md|json|txt|html|css|yaml|yml|toml|lock|sh|ps1|exe|dll|png|jpg|svg|csv|jsonl|log)$/i;

export interface DerivationContext {
  /** reward-related excerpts of README / docs, keyed by workspace-relative file */
  docs: { file: string; excerpt: string }[];
  /** e.g. "POST /api/buy", "GET /api/state" */
  endpoints: string[];
  /** e.g. "account.equity", "position.pnl" */
  fields: string[];
  /** files the endpoints / fields / docs came from */
  sources: string[];
}

export interface DeriveRewardRulesInput {
  objective: string;
  /** the user's own words (draft text, run chat) — its reward-related sentences go into the prompt */
  userText: string;
  /** '' when no folder is known yet */
  workspace: string;
  feedSamples?: unknown[];
  ollama: OllamaClient | null;
  /** '' → defaults only */
  model: string;
  signal?: AbortSignal;
  keepAlive?: string | null;
  /** revision (reward audit): the rules in force and why they are suspect */
  currentRules?: readonly RewardRule[];
  auditNote?: string | null;
  /** pre-collected context (tests / a second call in the same cycle) */
  context?: DerivationContext | null;
}

export interface DerivedRewardRules {
  rules: RewardRule[];
  explanation: string;
  sources: string[];
  /** the model that answered (null = defaults) */
  model: string | null;
  /** why the model was not used (null when it answered) */
  problem: string | null;
}

function isPlainObject(v: unknown): v is Record<string, unknown> {
  return typeof v === 'object' && v !== null && !Array.isArray(v);
}

function errorText(err: unknown): string {
  return err instanceof Error ? err.message : String(err);
}

function clip(text: string, max: number): string {
  const t = text.trim();
  return t.length > max ? `${t.slice(0, max - 1)}…` : t;
}

export function compactSample(value: unknown, max = DERIVATION_LIMITS.maxSampleChars): string {
  let text: string;
  try {
    text = typeof value === 'string' ? value : (JSON.stringify(value) ?? 'null');
  } catch {
    text = String(value);
  }
  return text.length > max ? `${text.slice(0, max - 1)}…` : text;
}

// ───────────────────────────── context: docs, API surface ─────────────────────────────

/** The paragraphs of a document that mention rewards, scores, PnL, wins, losses, errors, metrics … (≤ maxChars). */
export function rewardExcerpt(text: string, maxChars = DERIVATION_LIMITS.maxDocChars): string {
  const clean = text.replace(/^﻿/, '').replace(/\r\n?/g, '\n');
  const paragraphs = clean.split(/\n{2,}/).map((p) => p.trim()).filter(Boolean);
  const picked: string[] = [];
  let size = 0;
  for (const p of paragraphs) {
    if (!REWARD_WORDS.test(p)) continue;
    const part = p.length > 3000 ? `${p.slice(0, 2999)}…` : p;
    if (size + part.length + 2 > maxChars) break;
    picked.push(part);
    size += part.length + 2;
  }
  if (picked.length) return picked.join('\n\n');
  // nothing reward-related: the head of the document still says what the project is
  return clean.slice(0, Math.min(3000, maxChars)).trim();
}

const ENDPOINT_RES: RegExp[] = [
  /\b(GET|POST|PUT|PATCH|DELETE)\s+(\/[A-Za-z0-9_\-./:{}<>]+)/g,
  /\b(?:app|router|server|api)\.(get|post|put|patch|delete)\(\s*['"`](\/[^'"`\s]+)/g,
  /@(?:app|router|api|bp)\.(?:route|get|post|put|patch|delete)\(\s*['"](\/[^'"\s]+)/g,
  /\b(?:pathname|url|path)\s*===?\s*['"](\/api\/[^'"\s]+)/g,
];
const BARE_API_RE = /(?<![\w/])(\/api\/[A-Za-z0-9_\-./{}<>]+)/g;
const FIELD_RE = /\b([a-z][a-z0-9_]*(?:\.[a-z][a-z0-9_]*){1,3})\b/g;

/** Endpoints ("POST /api/buy") and data field paths ("account.equity") mentioned in a text. */
export function scanApiSurface(text: string): { endpoints: string[]; fields: Map<string, number> } {
  const endpoints = new Set<string>();
  for (const re of ENDPOINT_RES) {
    re.lastIndex = 0;
    for (const m of text.matchAll(re)) {
      const method = (m.length > 2 ? m[1] : 'GET').toUpperCase();
      const route = (m.length > 2 ? m[2] : m[1]).replace(/[.,;:)]+$/, '');
      if (route.length < 2 || route.length > 120) continue;
      endpoints.add(`${method} ${route}`);
    }
  }
  for (const m of text.matchAll(BARE_API_RE)) {
    const route = m[1].replace(/[.,;:)]+$/, '');
    if ([...endpoints].some((e) => e.endsWith(` ${route}`))) continue;
    if (route.length <= 120) endpoints.add(`ANY ${route}`);
  }
  const fields = new Map<string, number>();
  for (const m of text.matchAll(FIELD_RE)) {
    const name = m[1];
    const head = name.split('.')[0];
    if (head.length < 3 || FIELD_NOISE.has(head) || FILE_EXTENSION_TAIL.test(name) || /\.(?:length|push|map|filter|then|catch|json|get|set|has|keys|values|toFixed|toString)$/.test(name)) continue;
    if (!REWARD_WORDS.test(name) && !/\b(?:price|position|order|trade|account|state|balance|equity|pnl|qty|amount|side|fee|stake|bet|market|tick|signal|edge)\b/.test(name)) continue;
    fields.set(name, (fields.get(name) ?? 0) + 1);
  }
  return { endpoints: [...endpoints], fields };
}

async function readBounded(file: string, maxBytes: number): Promise<string | null> {
  try {
    const stat = await fsp.stat(file);
    if (!stat.isFile() || stat.size > maxBytes) return null;
    return await fsp.readFile(file, 'utf8');
  } catch {
    return null;
  }
}

/**
 * Reads the reward-related parts of README / docs (or what `excerpt` picks — §19 facts use their own) and the API
 * surface of docs + code (bounded; never throws).
 */
export async function collectDerivationContext(workspace: string, excerpt: (text: string) => string = rewardExcerpt): Promise<DerivationContext> {
  const context: DerivationContext = { docs: [], endpoints: [], fields: [], sources: [] };
  if (!workspace) return context;
  let files: string[];
  try {
    files = (await inspectWorkspace(workspace)).files;
  } catch {
    return context;
  }
  const usable = files.filter((f) => !SKIP_PATH_RE.test(f));
  const docFiles = usable.filter((f) => DOC_RE.test(f)).sort((a, b) => (/^readme/i.test(a) ? -1 : 0) - (/^readme/i.test(b) ? -1 : 0)).slice(0, DERIVATION_LIMITS.maxDocs);
  const endpoints = new Map<string, number>();
  const fields = new Map<string, number>();
  const sources = new Set<string>();
  const merge = (file: string, text: string) => {
    const found = scanApiSurface(text);
    let used = false;
    for (const e of found.endpoints) {
      endpoints.set(e, (endpoints.get(e) ?? 0) + 1);
      used = true;
    }
    for (const [name, n] of found.fields) {
      fields.set(name, (fields.get(name) ?? 0) + n);
      used = true;
    }
    if (used) sources.add(file);
  };
  for (const rel of docFiles) {
    const text = await readBounded(path.join(workspace, rel), 4 * DERIVATION_LIMITS.maxFileBytes);
    if (!text) continue;
    context.docs.push({ file: rel, excerpt: excerpt(text) });
    sources.add(rel);
    merge(rel, text);
  }
  const codeFiles = usable
    .filter((f) => !DOC_RE.test(f) && CODE_EXTENSIONS.has(path.extname(f).toLowerCase()) && !/(?:^|\/)(?:package-lock|pnpm-lock|yarn)\.\w+$/i.test(f))
    .slice(0, DERIVATION_LIMITS.maxCodeFiles);
  for (const rel of codeFiles) {
    const text = await readBounded(path.join(workspace, rel), DERIVATION_LIMITS.maxFileBytes);
    if (text) merge(rel, text);
  }
  const top = (map: Map<string, number>, max: number) =>
    [...map.entries()]
      .sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]))
      .slice(0, max)
      .map(([k]) => k);
  context.endpoints = top(endpoints, DERIVATION_LIMITS.maxEndpoints);
  context.fields = top(fields, DERIVATION_LIMITS.maxFields);
  context.sources = [...sources];
  return context;
}

/** Sentences of the user's text that talk about rewards (+ / −, good / bad, profit / loss …). */
export function rewardSentences(text: string, maxChars = 3000): string {
  const sentences = text
    .replace(/\r\n?/g, '\n')
    .split(/(?<=[.!?])\s+|\n+/)
    .map((s) => s.trim())
    .filter(Boolean);
  const picked = sentences.filter((s) => REWARD_WORDS.test(s) || /(?:^|\s)[+−-]\s|\bplus\b|\bminus\b|\bgood\b|\bbad\b|\bbetter\b|\bworse\b/i.test(s));
  const out = (picked.length ? picked : sentences).join(' ');
  return clip(out, maxChars);
}

// ───────────────────────────── validation ─────────────────────────────

function slugId(text: string): string {
  return text
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, '_')
    .replace(/^_+|_+$/g, '')
    .split('_')
    .filter(Boolean)
    .slice(0, 4)
    .join('_')
    .slice(0, 40);
}

function uniqueRuleId(base: string, used: Set<string>, index: number): string {
  let id = RULE_ID_RE.test(base) ? base : `r${index + 1}`;
  if (used.has(id)) {
    let n = 2;
    while (used.has(`${id}_${n}`)) n++;
    id = `${id}_${n}`.slice(0, 40);
  }
  used.add(id);
  return id;
}

function normalizeSign(value: unknown): '+' | '-' | null {
  if (value === '+' || value === 'plus' || value === 'positive' || value === 'reward') return '+';
  if (value === '-' || value === '−' || value === 'minus' || value === 'negative' || value === 'penalty') return '-';
  if (typeof value === 'string') {
    const t = value.trim().toLowerCase();
    if (t.startsWith('+') || t === 'good') return '+';
    if (t.startsWith('-') || t.startsWith('−') || t === 'bad') return '-';
  }
  return null;
}

function clampWeight(value: unknown): number {
  const n = typeof value === 'number' ? value : typeof value === 'string' ? Number(value) : Number.NaN;
  if (!Number.isFinite(n)) return 1;
  return Math.min(DERIVATION_LIMITS.maxWeight, Math.max(DERIVATION_LIMITS.minWeight, Math.round(n * 100) / 100));
}

/** The objective-mirroring defaults: "+ the objective's metric improves" / "− it gets worse". */
export function defaultDerivedRules(objective: string, sign?: '+' | '-'): RewardRule[] {
  const what = clip(objective.replace(/\s+/g, ' '), 120) || 'the objective';
  const rules: RewardRule[] = [
    {
      id: 'objective_improves',
      sign: '+',
      description: "the objective's metric improves after the decision",
      weight: 1,
      definition: `the measurable outcome named in the objective ("${what}") gets better between the decision step and the first later step where its outcome is known`,
      source: 'derived',
    },
    {
      id: 'objective_worsens',
      sign: '-',
      description: "the objective's metric gets worse after the decision",
      weight: 1,
      definition: `the measurable outcome named in the objective ("${what}") gets worse between the decision step and the first later step where its outcome is known`,
      source: 'derived',
    },
  ];
  return sign ? rules.filter((r) => r.sign === sign) : rules;
}

/**
 * Validates a derived rule list (model output or a revision): 2–6 rules, at least one + and one − (else the
 * objective-mirroring defaults fill the gap), weights 0.5–10, unique descriptions, non-empty definitions, ids from
 * the description, `source: 'derived'`. Never throws — unusable entries are dropped.
 */
export function validateDerivedRules(raw: unknown, objective: string): RewardRule[] {
  const list = Array.isArray(raw) ? raw : isPlainObject(raw) && Array.isArray(raw.rules) ? raw.rules : [];
  const used = new Set<string>();
  const seen = new Set<string>();
  const rules: RewardRule[] = [];
  for (const item of list) {
    if (!isPlainObject(item)) continue;
    const description = clip(asText(item.description, DERIVATION_LIMITS.maxDescriptionChars).replace(/\s+/g, ' '), DERIVATION_LIMITS.maxDescriptionChars);
    if (!description) continue;
    const key = description.toLowerCase().replace(/[^a-z0-9]+/g, ' ').trim();
    if (!key || seen.has(key)) continue;
    const sign = normalizeSign(item.sign) ?? (/\b(?:loss|lose|lost|wrong|error|fail|penal|worse|reject|miss|drawdown|late|slow)\b/i.test(description) ? '-' : '+');
    let definition = clip(asText(item.definition, DERIVATION_LIMITS.maxDefinitionChars).replace(/\s+/g, ' '), DERIVATION_LIMITS.maxDefinitionChars);
    if (!definition) definition = description;
    seen.add(key);
    rules.push({
      id: uniqueRuleId(slugId(typeof item.id === 'string' && item.id.trim() ? item.id : description), used, rules.length),
      sign,
      description,
      weight: clampWeight(item.weight),
      definition,
      source: 'derived',
    });
    if (rules.length >= DERIVATION_LIMITS.maxRules) break;
  }
  const missing: ('+' | '-')[] = [];
  if (!rules.some((r) => r.sign === '+')) missing.push('+');
  if (!rules.some((r) => r.sign === '-')) missing.push('-');
  for (const sign of missing) {
    const [fallback] = defaultDerivedRules(objective, sign);
    if (rules.length >= DERIVATION_LIMITS.maxRules) rules.pop();
    fallback.id = uniqueRuleId(fallback.id, used, rules.length);
    rules.push(fallback);
  }
  return rules;
}

// ───────────────────────────── the model call ─────────────────────────────

export const DERIVE_RULES_SCHEMA = {
  type: 'object',
  properties: {
    rules: {
      type: 'array',
      minItems: 2,
      maxItems: 6,
      items: {
        type: 'object',
        properties: {
          sign: { type: 'string', enum: ['+', '-'] },
          description: { type: 'string' },
          weight: { type: 'number' },
          definition: { type: 'string' },
        },
        required: ['sign', 'description', 'weight', 'definition'],
      },
    },
    explanation: { type: 'string' },
    sources: { type: 'array', items: { type: 'string' } },
  },
  required: ['rules', 'explanation', 'sources'],
} as const;

export function buildDeriveRulesPrompt(input: {
  objective: string;
  userText: string;
  context: DerivationContext;
  feedSamples: unknown[];
  currentRules?: readonly RewardRule[];
  auditNote?: string | null;
}): { system: string; user: string } {
  const revision = !!(input.currentRules?.length && input.auditNote);
  const system = [
    'You define the reward rules of a live reinforcement-learning run: what "better" means for its objective, measured from the data the run can actually observe.',
    `Reply with JSON only: {"rules": [{"sign": "+" or "-", "description": "...", "weight": 0.5-10, "definition": "..."}], "explanation": "...", "sources": ["..."]}.`,
    `- ${DERIVATION_LIMITS.minRules}–${DERIVATION_LIMITS.maxRules} rules, at least one "+" (what earns reward) and one "-" (what costs reward). Prefer few, decisive rules over many vague ones.`,
    '- "description": one plain sentence a person can read in a settings panel (e.g. "the trade made money").',
    '- "definition": HOW it is measured — name the observation field, event or endpoint and the computation, e.g. "account.equity delta between the decision step and the first later step with a settled trade" or "an order rejected by POST /api/buy". Only name fields, endpoints and files that appear in the material below; never invent them.',
    '- "weight": relative importance (1 = normal, 2 = important; 0.5–10).',
    '- Rules must reward the objective itself, not a proxy the policy can game (e.g. never "+ for every trade"; instead "+ when the trade settled with a gain").',
    '- "explanation": one paragraph starting with "I\'ll measure progress like this:" that says which sources you used and how the rules follow from the objective.',
    '- "sources": the file names / endpoints / fields you relied on.',
    revision ? '- This is a REVISION: keep what works, fix what the audit note describes, and explain what changed.' : '',
  ]
    .filter(Boolean)
    .join('\n');
  const parts: string[] = [`# Objective\n${clip(input.objective, 3000)}`];
  const sentences = rewardSentences(input.userText);
  if (sentences) parts.push(`# What the user said about rewards\n${sentences}`);
  if (revision) {
    parts.push(
      `# Rules in force (suspect)\n${input.currentRules!.map((r) => `- ${r.sign} "${r.description}" (weight ${r.weight})${r.definition ? ` — measured as: ${r.definition}` : ''}`).join('\n')}`,
      `# Reward audit note\n${clip(input.auditNote!, 1500)}`,
    );
  }
  for (const doc of input.context.docs) parts.push(`# ${doc.file} (reward-related parts)\n${doc.excerpt}`);
  if (input.context.endpoints.length || input.context.fields.length) {
    parts.push(
      `# API surface found in docs and code\n${input.context.endpoints.length ? `Endpoints: ${input.context.endpoints.join(', ')}\n` : ''}${input.context.fields.length ? `Fields: ${input.context.fields.join(', ')}` : ''}`.trim(),
    );
  }
  if (input.feedSamples.length) {
    parts.push(`# Sample observations (as the feed delivers them)\n${input.feedSamples.slice(0, DERIVATION_LIMITS.maxSamples).map((s) => `- ${compactSample(s)}`).join('\n')}`);
  }
  if (!input.context.docs.length && !input.context.endpoints.length && !input.feedSamples.length) {
    parts.push('# Note\nNo project files or observations are available yet — derive the rules from the objective and the user\'s words; the definitions may name the fields an observation will most likely carry.');
  }
  return { system, user: parts.join('\n\n') };
}

function parseDerived(value: unknown, objective: string, fallbackSources: string[]): Omit<DerivedRewardRules, 'model' | 'problem'> {
  const obj = asObject(value);
  const rules = validateDerivedRules(obj.rules, objective);
  if (!Array.isArray(obj.rules) || !obj.rules.length) throw new Error('"rules" must be a list of 2–6 reward rules');
  const explanation = clip(asText(obj.explanation, DERIVATION_LIMITS.maxExplanationChars), DERIVATION_LIMITS.maxExplanationChars);
  if (!explanation) throw new Error('"explanation" must say how progress is measured');
  const sources = asTextList(obj.sources, DERIVATION_LIMITS.maxSources, 200);
  return { rules, explanation, sources: sources.length ? sources : fallbackSources };
}

/**
 * One judge-model call → validated rules (2–6, + and −, definitions, `source: 'derived'`), explanation and sources.
 * Without a model, or when it does not answer usable JSON, the objective-mirroring defaults come back with the
 * problem noted in `explanation` (never throws, except when `signal` aborts).
 */
export async function deriveRewardRules(input: DeriveRewardRulesInput): Promise<DerivedRewardRules> {
  const objective = input.objective.trim() || input.userText.trim();
  const context = input.context ?? (await collectDerivationContext(input.workspace));
  const samples = (input.feedSamples ?? []).slice(0, DERIVATION_LIMITS.maxSamples);
  const model = input.model.trim();
  const fallbackSources = [...new Set([...context.sources, ...(samples.length ? ['sample observations'] : [])])];
  const defaults = (problem: string): DerivedRewardRules => ({
    rules: input.currentRules?.length ? input.currentRules.map((r) => ({ ...r })) : validateDerivedRules(defaultDerivedRules(objective), objective),
    explanation: input.currentRules?.length
      ? `The rules stay as they are — a revision was not possible (${problem}).`
      : `I'll measure progress like this: reward when the objective's own metric improves after a decision, penalty when it gets worse. These are the defaults because ${problem}; edit them freely or say "change the rules …".`,
    sources: fallbackSources,
    model: null,
    problem,
  });
  if (!input.ollama || !model) return defaults(model ? 'no model is available' : 'no judge model is selected');
  const prompt = buildDeriveRulesPrompt({ objective, userText: input.userText, context, feedSamples: samples, currentRules: input.currentRules, auditNote: input.auditNote });
  try {
    const result = await callModelJson({
      ollama: input.ollama,
      model,
      system: prompt.system,
      user: prompt.user,
      schema: DERIVE_RULES_SCHEMA as unknown as Record<string, unknown>,
      keepAlive: input.keepAlive ?? undefined,
      numCtx: 16384,
      temperature: 0.2,
      signal: input.signal,
      validate: (value) => parseDerived(value, objective, fallbackSources),
    });
    return { ...result, model, problem: null };
  } catch (err) {
    if (isAbortLike(err) || input.signal?.aborted) throw err;
    const problem = err instanceof ModelJsonError ? err.message : errorText(err);
    return defaults(`the model did not answer usable JSON (${clip(problem, 200)})`);
  }
}

// ───────────────────────────── definitions vs. reward code ─────────────────────────────

/** Measurable tokens named by a definition: dotted field paths, endpoint paths, back-ticked names. */
export function definitionTokens(definition: string | null | undefined): string[] {
  if (!definition) return [];
  const tokens = new Set<string>();
  for (const m of definition.matchAll(/\b([A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)+)\b/g)) if (!FILE_EXTENSION_TAIL.test(m[1])) tokens.add(m[1]);
  for (const m of definition.matchAll(/(\/[A-Za-z0-9_\-./{}]{2,})/g)) tokens.add(m[1].replace(/[.,;:)]+$/, ''));
  for (const m of definition.matchAll(/`([^`\n]{2,80})`/g)) tokens.add(m[1].trim());
  return [...tokens];
}

/**
 * Rules whose definition names fields / endpoints the reward module never mentions (the setup quality round asks the
 * builder to measure what the definition says). A definition without measurable tokens is not checked.
 */
export function unusedDefinitions(rules: readonly RewardRule[], rewardSource: string): { ruleId: string; tokens: string[] }[] {
  const source = rewardSource.toLowerCase();
  const out: { ruleId: string; tokens: string[] }[] = [];
  for (const rule of rules) {
    const tokens = definitionTokens(rule.definition);
    if (!tokens.length) continue;
    const used = tokens.some((token) => {
      const t = token.toLowerCase();
      if (source.includes(t)) return true;
      const tail = t.split(/[./]/).filter(Boolean).pop() ?? t;
      return tail.length >= 3 && source.includes(tail);
    });
    if (!used) out.push({ ruleId: rule.id, tokens });
  }
  return out;
}

// ───────────────────────────── reward alignment audit (§14.1) ─────────────────────────────

export type RewardAuditVerdict = 'aligned' | 'degenerate' | 'unknown';

export interface RuleStat {
  /** mean absolute contribution of the rule per scored step */
  meanAbs: number;
  /** distinct values the rule took (1 = never changes) */
  distinct: number;
}

export interface AuditVersionEntry {
  version: number;
  /** e.g. "champion", "candidate", "shadow" */
  label: string;
  replayReward: number | null;
  /** mean of the reward module's objective_metric() over the same window (null = not observable) */
  objectiveMetric: number | null;
  ruleStats?: Record<string, RuleStat> | null;
}

const EPS = 1e-9;

/**
 * Deterministic part of the audit: degenerate when the reward is constant across versions (and its rules never
 * change), dominated by a single rule that never changes, or opposite in sign to the objective's own metric; aligned
 * when reward and metric move together; unknown otherwise (the judge model may still decide).
 */
export function heuristicRewardAudit(entries: readonly AuditVersionEntry[]): { verdict: RewardAuditVerdict; note: string } {
  const scored = entries.filter((e) => e.replayReward !== null);
  const fmt = (n: number | null) => (n === null ? 'n/a' : String(Math.round(n * 10000) / 10000));
  const label = (e: AuditVersionEntry) => `v${e.version} (${e.label})`;
  for (const e of scored) {
    const stats = e.ruleStats;
    if (!stats) continue;
    const ids = Object.keys(stats);
    const total = ids.reduce((s, id) => s + Math.abs(stats[id].meanAbs), 0);
    if (ids.length < 2 || total <= EPS) continue;
    const dominant = ids.find((id) => Math.abs(stats[id].meanAbs) / total >= 0.9 && stats[id].distinct <= 1);
    if (dominant) {
      return {
        verdict: 'degenerate',
        note: `The reward of ${label(e)} is dominated by rule "${dominant}" (${Math.round((Math.abs(stats[dominant].meanAbs) / total) * 100)} % of the magnitude) which never changes — the other rules cannot influence the decision.`,
      };
    }
  }
  if (scored.length >= 2) {
    const first = scored[0].replayReward!;
    const constant = scored.every((e) => Math.abs(e.replayReward! - first) <= EPS);
    if (constant) {
      const stats = scored.filter((e) => e.ruleStats);
      const frozen = stats.length > 0 && stats.every((e) => Object.values(e.ruleStats!).every((s) => s.distinct <= 1));
      if (frozen) {
        return { verdict: 'degenerate', note: `Every version earns exactly ${fmt(first)} per step and no rule ever changes its value — the reward cannot tell the versions apart.` };
      }
      return { verdict: 'unknown', note: `Every version earns exactly ${fmt(first)} per step on the holdout window — the reward may not distinguish them.` };
    }
  }
  const measured = scored.filter((e) => e.objectiveMetric !== null);
  if (measured.length >= 2) {
    let best: [AuditVersionEntry, AuditVersionEntry] | null = null;
    for (let i = 0; i < measured.length; i++) {
      for (let j = i + 1; j < measured.length; j++) {
        const a = measured[i];
        const b = measured[j];
        if (!best || Math.abs(a.replayReward! - b.replayReward!) > Math.abs(best[0].replayReward! - best[1].replayReward!)) best = [a, b];
      }
    }
    if (best) {
      const [a, b] = best;
      const dr = a.replayReward! - b.replayReward!;
      const dm = a.objectiveMetric! - b.objectiveMetric!;
      if (Math.abs(dr) > EPS && Math.abs(dm) > EPS) {
        if (dr * dm < 0) {
          return {
            verdict: 'degenerate',
            note: `The reward ranks the versions the opposite way from the objective's own metric: ${label(a)} earns ${fmt(a.replayReward)} vs ${label(b)} ${fmt(b.replayReward)}, but the objective metric is ${fmt(a.objectiveMetric)} vs ${fmt(b.objectiveMetric)}.`,
          };
        }
        return {
          verdict: 'aligned',
          note: `Reward and objective metric move together: ${label(a)} ${fmt(a.replayReward)} / ${fmt(a.objectiveMetric)} vs ${label(b)} ${fmt(b.replayReward)} / ${fmt(b.objectiveMetric)}.`,
        };
      }
    }
  }
  if (measured.length === 1 && scored.length === 1) {
    const e = measured[0];
    const r = e.replayReward!;
    const m = e.objectiveMetric!;
    if (Math.abs(r) > EPS && Math.abs(m) > EPS && r * m < 0) {
      return {
        verdict: 'degenerate',
        note: `${label(e)} earns ${r > 0 ? 'positive' : 'negative'} reward (${fmt(r)} per step) while the objective's own metric goes the other way (${fmt(m)}) — the rules reward something other than the objective.`,
      };
    }
    if (Math.abs(r) > EPS && Math.abs(m) > EPS) return { verdict: 'aligned', note: `${label(e)}: reward ${fmt(r)} per step and objective metric ${fmt(m)} have the same sign.` };
  }
  if (!measured.length) return { verdict: 'unknown', note: 'The reward module exports no objective_metric(), so the reward cannot be compared with the objective\'s own metric.' };
  return { verdict: 'unknown', note: 'Reward and objective metric do not differ enough between the versions to judge alignment.' };
}

export const REWARD_AUDIT_SCHEMA = {
  type: 'object',
  properties: {
    verdict: { type: 'string', enum: ['aligned', 'degenerate', 'unknown'] },
    note: { type: 'string' },
  },
  required: ['verdict', 'note'],
} as const;

export function buildRewardAuditPrompt(input: {
  objective: string;
  rules: readonly RewardRule[];
  entries: readonly AuditVersionEntry[];
  heuristic: { verdict: RewardAuditVerdict; note: string };
}): { system: string; user: string } {
  const system = [
    'You audit whether the reward of a live reinforcement-learning run still measures its objective.',
    'Answer "degenerate" when the reward is constant across versions, opposite in sign to the objective\'s own metric, or dominated by a single rule that never changes; "aligned" when reward and objective metric agree; "unknown" when the numbers do not allow a judgement.',
    'Reply with JSON only: {"verdict": "aligned" | "degenerate" | "unknown", "note": "one or two sentences with the numbers that justify it"}.',
  ].join('\n');
  const fmt = (n: number | null) => (n === null ? 'n/a' : String(Math.round(n * 10000) / 10000));
  const user = [
    `# Objective\n${clip(input.objective, 2000)}`,
    `# Reward rules\n${input.rules.map((r) => `- ${r.sign} "${r.description}" (weight ${r.weight})${r.definition ? ` — measured as: ${r.definition}` : ''}`).join('\n')}`,
    `# Versions on the same holdout window\n${input.entries
      .map((e) => {
        const stats = e.ruleStats
          ? ` · rules: ${Object.entries(e.ruleStats)
              .map(([id, s]) => `${id} mean |${fmt(s.meanAbs)}| ${s.distinct <= 1 ? 'constant' : `${s.distinct} distinct values`}`)
              .join(', ')}`
          : '';
        return `- v${e.version} (${e.label}): replay reward ${fmt(e.replayReward)} per step · objective metric ${fmt(e.objectiveMetric)}${stats}`;
      })
      .join('\n')}`,
    `# Deterministic check\n${input.heuristic.verdict}: ${input.heuristic.note}`,
  ].join('\n\n');
  return { system, user };
}

/**
 * The full audit: the deterministic verdict when it is decisive, else the judge model (when available), else
 * `unknown`. Never throws except on abort.
 */
export async function auditRewardAlignment(input: {
  objective: string;
  rules: readonly RewardRule[];
  entries: readonly AuditVersionEntry[];
  ollama: OllamaClient | null;
  model: string;
  signal?: AbortSignal;
  keepAlive?: string | null;
}): Promise<{ verdict: RewardAuditVerdict; note: string; judged: boolean }> {
  const heuristic = heuristicRewardAudit(input.entries);
  if (heuristic.verdict !== 'unknown' || !input.ollama || !input.model.trim()) return { ...heuristic, judged: false };
  const prompt = buildRewardAuditPrompt({ objective: input.objective, rules: input.rules, entries: input.entries, heuristic });
  try {
    const result = await callModelJson({
      ollama: input.ollama,
      model: input.model.trim(),
      system: prompt.system,
      user: prompt.user,
      schema: REWARD_AUDIT_SCHEMA as unknown as Record<string, unknown>,
      keepAlive: input.keepAlive ?? undefined,
      numCtx: 8192,
      temperature: 0,
      maxAttempts: 1,
      signal: input.signal,
      validate: (value): { verdict: RewardAuditVerdict; note: string } => {
        const obj = asObject(value);
        const raw = typeof obj.verdict === 'string' ? obj.verdict.trim().toLowerCase() : '';
        const verdict: RewardAuditVerdict | null = raw === 'aligned' || raw === 'degenerate' || raw === 'unknown' ? raw : null;
        if (!verdict) throw new Error('"verdict" must be aligned, degenerate or unknown');
        return { verdict, note: clip(asText(obj.note, 600), 600) || heuristic.note };
      },
    });
    return { ...result, judged: true };
  } catch (err) {
    if (isAbortLike(err) || input.signal?.aborted) throw err;
    return { ...heuristic, judged: false };
  }
}

/** One line per rule for thread entries and prompts: "+ made money (w 2) — measured as: …". */
export function describeDerivedRules(rules: readonly RewardRule[]): string {
  return rules
    .map((r) => `- ${r.sign === '+' ? '+' : '−'} ${r.description} (weight ${r.weight})${r.definition ? ` — measured as: ${r.definition}` : ''}`)
    .join('\n');
}
