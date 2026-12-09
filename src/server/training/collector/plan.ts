import path from 'node:path';
import type { CollectorPlan, CollectorPlanSource, CollectorSourceKind } from '../../../shared/collector';
import type { DatasetKind, HfDatasetHit } from '../../../shared/protocol';
import type { OllamaClient } from '../../ollama/types';
import { isValidRepoId } from '../hf';
import { chatJson } from '../llm';
import { isAbortError, isPlainObject, truncateText } from '../util';

/**
 * Planning (SPEC-PHASE3.md §10.2 step 1): keywords → Hugging Face dataset search → teacher JSON plan with ≤ 8 sources,
 * validated here (kinds, targets, HF repos checked against the search results, user URLs always included).
 */

export const MAX_PLAN_SOURCES = 8;
const MAX_TARGET = 500;
const MAX_WHY = 500;
const MAX_RISKS = 12;

const KIND_ALIASES: Record<string, CollectorSourceKind> = {
  huggingface: 'huggingface',
  hugging_face: 'huggingface',
  'hugging face': 'huggingface',
  hf: 'huggingface',
  hf_dataset: 'huggingface',
  dataset: 'huggingface',
  website: 'website',
  web: 'website',
  site: 'website',
  docs: 'website',
  documentation: 'website',
  webpage: 'website',
  api: 'api',
  public_api: 'api',
  rest_api: 'api',
  rss: 'rss',
  feed: 'rss',
  atom: 'rss',
  rss_feed: 'rss',
  synthetic: 'synthetic',
  generated: 'synthetic',
  synthetic_generation: 'synthetic',
  local_folder: 'local_folder',
  folder: 'local_folder',
  local: 'local_folder',
  files: 'local_folder',
};

export function normalizeSourceKind(raw: unknown): CollectorSourceKind | null {
  if (typeof raw !== 'string') return null;
  return KIND_ALIASES[raw.trim().toLowerCase().replace(/-/g, '_')] ?? KIND_ALIASES[raw.trim().toLowerCase()] ?? null;
}

export function isHttpUrl(value: string): boolean {
  try {
    const u = new URL(value);
    return (u.protocol === 'http:' || u.protocol === 'https:') && !!u.hostname;
  } catch {
    return false;
  }
}

/** "https://huggingface.co/datasets/owner/name" → "owner/name". */
export function normalizeHfTarget(target: string): string {
  const m = /^(?:https?:\/\/)?(?:www\.)?huggingface\.co\/datasets\/([^?#]+?)\/?(?:[?#].*)?$/i.exec(target.trim());
  const repo = m ? m[1] : target.trim();
  return repo.split('/').slice(0, 2).join('/');
}

// ───────────────────────────── keywords ─────────────────────────────

const STOPWORDS = new Set(
  'a an and are as at be by for from get give i in into is it its like me my of on or our some that the their them these this those to up updated daily weekly with want wants need data dataset datasets about new collect collection examples example lots many more every each find also plus which who what when where how than then there here we you your use using used good best high quality'.split(
    ' ',
  ),
);

/** Fallback search queries from the description (no model call). */
export function heuristicKeywords(description: string, max = 3): string[] {
  const words = description
    .toLowerCase()
    .replace(/https?:\/\/\S+/g, ' ')
    .split(/[^\p{L}\p{N}+#.-]+/u)
    .map((w) => w.replace(/^[.-]+|[.-]+$/g, ''))
    .filter((w) => w.length >= 3 && !STOPWORDS.has(w) && !/^\d+$/.test(w));
  const unique = [...new Set(words)];
  const out: string[] = [];
  if (unique.length >= 2) out.push(`${unique[0]} ${unique[1]}`);
  for (const w of unique) {
    if (out.length >= max) break;
    if (!out.includes(w)) out.push(w);
  }
  return out.slice(0, max);
}

export async function extractKeywords(ollama: OllamaClient, model: string, description: string, signal?: AbortSignal): Promise<string[]> {
  const schema = { type: 'object', properties: { keywords: { type: 'array', items: { type: 'string' } } }, required: ['keywords'] };
  try {
    return await chatJson(
      ollama,
      model,
      [
        {
          role: 'user',
          content: `Give 2-4 short English search queries (1-3 words each) to find Hugging Face datasets for this data request:\n"${truncateText(description, 1500)}"\nReply as JSON: {"keywords": ["…"]}.`,
        },
      ],
      schema,
      {
        signal,
        temperature: 0.2,
        numPredict: 200,
        retries: 1,
        validate: (value) => {
          if (!isPlainObject(value) || !Array.isArray(value.keywords)) return null;
          const list = [
            ...new Set(
              value.keywords
                .filter((k): k is string => typeof k === 'string')
                .map((k) => k.trim().replace(/\s+/g, ' '))
                .filter((k) => k.length >= 2 && k.length <= 60),
            ),
          ];
          return list.length ? list.slice(0, 4) : null;
        },
      },
    );
  } catch (err) {
    if (isAbortError(err)) throw err;
    return heuristicKeywords(description);
  }
}

export interface HfSearchOutcome {
  hits: HfDatasetHit[];
  /** first error message when every search failed (offline, rate limited) */
  error: string | null;
}

/** Searches each keyword (≤ 6 hits each), deduped, most downloaded first, ≤ 15. */
export async function searchHfDatasets(
  search: (query: string, limit: number) => Promise<HfDatasetHit[]>,
  keywords: string[],
  signal?: AbortSignal,
): Promise<HfSearchOutcome> {
  const byId = new Map<string, HfDatasetHit>();
  let failures = 0;
  let error: string | null = null;
  for (const keyword of keywords) {
    if (signal?.aborted) break;
    try {
      for (const hit of await search(keyword, 6)) if (hit.id && !byId.has(hit.id)) byId.set(hit.id, hit);
    } catch (err) {
      failures++;
      error ??= err instanceof Error ? err.message : String(err);
    }
  }
  const hits = [...byId.values()].sort((a, b) => b.downloads - a.downloads).slice(0, 15);
  return { hits, error: failures > 0 && failures === keywords.length ? error : null };
}

// ───────────────────────────── plan ─────────────────────────────

export interface PlanInput {
  description: string;
  datasetKind: DatasetKind;
  urls: string[];
  hits: HfDatasetHit[];
  hfError: string | null;
  /** earlier revise instructions (feedback on previous plans) */
  feedback: string[];
  previousPlan: CollectorPlan | null;
}

export const PLAN_SCHEMA = {
  type: 'object',
  properties: {
    summary: { type: 'string' },
    sources: {
      type: 'array',
      items: {
        type: 'object',
        properties: {
          kind: { type: 'string', enum: ['huggingface', 'website', 'api', 'rss', 'synthetic', 'local_folder'] },
          target: { type: 'string' },
          why: { type: 'string' },
          estimatedItems: { type: ['number', 'null'] },
        },
        required: ['kind', 'target', 'why'],
      },
    },
    exampleFormat: { type: 'string' },
    risks: { type: 'array', items: { type: 'string' } },
  },
  required: ['summary', 'sources', 'exampleFormat', 'risks'],
};

const PLAN_SYSTEM = [
  'You plan data collection for fine-tuning datasets in Somnus AI DevTool, a local AI app.',
  'An agent will later write a polite collector program that fetches ONLY the sources you propose (it obeys robots.txt, waits ≥ 1 s between requests per host, identifies itself and never logs in).',
  'Propose only public, legal sources: no logins, paywalls, CAPTCHAs, private or personal data, and no sites whose terms forbid automated collection (most social networks).',
  'Reply with JSON only.',
].join(' ');

export function buildPlanMessages(input: PlanInput): { role: 'system' | 'user'; content: string }[] {
  const lines: string[] = [];
  lines.push(`DATA REQUEST:\n"${truncateText(input.description, 4000)}"`);
  lines.push(
    `Dataset kind: ${input.datasetKind === 'preference' ? 'preference pairs (prompt, chosen answer, rejected answer)' : 'chat examples (user message → assistant answer)'}.`,
  );
  if (input.urls.length) lines.push(`Starting URLs from the user (include each one as a source):\n${input.urls.map((u) => `- ${u}`).join('\n')}`);
  if (input.hits.length) {
    lines.push(
      `Hugging Face datasets found by search (use a "huggingface" source ONLY with an id from this list, and only when it fits the request):\n${input.hits
        .map((h) => `- ${h.id} · ${h.downloads} downloads · ${h.likes} likes${h.gated ? ' · GATED (needs an account — avoid)' : ''}${h.description ? ` · ${truncateText(h.description, 200)}` : ''}`)
        .join('\n')}`,
    );
  } else if (input.hfError) {
    lines.push(`The Hugging Face search failed (${truncateText(input.hfError, 200)}); propose Hugging Face datasets only if you are sure the repo id exists.`);
  } else {
    lines.push('The Hugging Face search found no datasets for this request.');
  }
  if (input.previousPlan) {
    lines.push(
      `PREVIOUS PLAN (the user asked for changes):\n${input.previousPlan.sources.map((s) => `- ${s.kind}: ${s.target}${s.approved ? '' : ' (not approved)'}`).join('\n')}`,
    );
  }
  if (input.feedback.length) lines.push(`USER FEEDBACK — follow it:\n${input.feedback.map((f) => `- ${truncateText(f, 1000)}`).join('\n')}`);
  lines.push(
    [
      'Make a plan with 1 to 8 sources. Source kinds:',
      '- "huggingface": target = dataset repo id (owner/name) from the list above.',
      '- "website": target = https URL of a public site, docs or article index.',
      '- "api": target = https URL of a public API endpoint that needs no key.',
      '- "rss": target = https URL of an RSS/Atom feed (best for "new", "latest", "updated daily").',
      '- "synthetic": target = a topic the teacher model writes examples about (when public data is scarce).',
      '- "local_folder": target = absolute folder path (only if the user mentioned a folder).',
      'For each source: "why" (one sentence) and "estimatedItems" (items per run, or null).',
      '"exampleFormat": how one raw item becomes training examples (e.g. "headline + article text → user asks for a summary, assistant answers with the summary").',
      '"risks": terms of service, rate limits, licences and data quality concerns (short sentences).',
      '"summary": 1-2 sentences describing the plan.',
    ].join('\n'),
  );
  return [
    { role: 'system', content: PLAN_SYSTEM },
    { role: 'user', content: lines.join('\n\n') },
  ];
}

export interface PlanValidationContext {
  hits: HfDatasetHit[];
  /** the search failed: HF ids can't be checked */
  hfUnverified: boolean;
  urls: string[];
  description: string;
}

function mentioned(description: string, repo: string): boolean {
  return description.toLowerCase().includes(repo.toLowerCase());
}

/**
 * Validates a teacher plan. Invalid sources are dropped (and noted in `risks` when that matters); gated datasets are
 * kept unapproved; user URLs missing from the plan are added. Null when no usable source remains.
 */
export function validatePlan(value: unknown, ctx: PlanValidationContext): CollectorPlan | null {
  if (!isPlainObject(value) || !Array.isArray(value.sources)) return null;
  const risks: string[] = [];
  const hitById = new Map(ctx.hits.map((h) => [h.id.toLowerCase(), h]));
  const sources: CollectorPlanSource[] = [];
  const keys = new Set<string>();
  const add = (source: Omit<CollectorPlanSource, 'id'>) => {
    const key = `${source.kind}|${source.kind === 'website' || source.kind === 'rss' || source.kind === 'api' ? source.target.replace(/\/+$/, '').toLowerCase() : source.target.toLowerCase()}`;
    if (keys.has(key) || sources.length >= MAX_PLAN_SOURCES) return false;
    keys.add(key);
    sources.push({ ...source, id: `s${sources.length + 1}` });
    return true;
  };

  for (const raw of value.sources) {
    if (!isPlainObject(raw)) continue;
    const kind = normalizeSourceKind(raw.kind);
    let target = typeof raw.target === 'string' ? raw.target.trim().slice(0, MAX_TARGET) : '';
    if (!kind || !target) continue;
    const why = typeof raw.why === 'string' ? raw.why.trim().slice(0, MAX_WHY) : '';
    const est = typeof raw.estimatedItems === 'number' && Number.isFinite(raw.estimatedItems) && raw.estimatedItems >= 0 ? Math.round(raw.estimatedItems) : null;
    let approved = true;
    switch (kind) {
      case 'huggingface': {
        target = normalizeHfTarget(target);
        if (!isValidRepoId(target)) continue;
        const hit = hitById.get(target.toLowerCase());
        if (hit) {
          target = hit.id;
          if (hit.gated) {
            approved = false;
            risks.push(`${hit.id} is gated on Hugging Face (it needs an account and accepted terms) — left unapproved.`);
          }
        } else if (mentioned(ctx.description, target)) {
          // the user named it explicitly
        } else if (ctx.hfUnverified) {
          risks.push(`${target} could not be verified on Hugging Face (the search failed).`);
        } else {
          risks.push(`Dropped the Hugging Face dataset "${target}": it was not found by the search.`);
          continue;
        }
        break;
      }
      case 'website':
      case 'api':
      case 'rss':
        if (!isHttpUrl(target)) continue;
        break;
      case 'local_folder':
        if (!path.isAbsolute(target)) continue;
        break;
      case 'synthetic':
        break;
    }
    add({ kind, target, why, estimatedItems: est, approved });
  }

  for (const url of ctx.urls) {
    const known = sources.some((s) => s.target.replace(/\/+$/, '').toLowerCase() === url.replace(/\/+$/, '').toLowerCase());
    if (!known && !add({ kind: 'website', target: url, why: 'Starting URL you provided.', estimatedItems: null, approved: true })) {
      if (sources.length >= MAX_PLAN_SOURCES) risks.push(`The plan is full (${MAX_PLAN_SOURCES} sources); ${url} was not added.`);
    }
  }
  if (sources.length === 0) return null;

  const teacherRisks = Array.isArray(value.risks)
    ? value.risks.filter((r): r is string => typeof r === 'string').map((r) => r.trim().slice(0, 300)).filter(Boolean)
    : [];
  const summary = typeof value.summary === 'string' ? value.summary.trim().slice(0, 1000) : '';
  const exampleFormat = typeof value.exampleFormat === 'string' && value.exampleFormat.trim() ? value.exampleFormat.trim().slice(0, 1000) : '';
  return {
    summary: summary || `Collect data from ${sources.length} source${sources.length === 1 ? '' : 's'}.`,
    sources,
    exampleFormat: exampleFormat || 'Each raw item → self-contained questions a user might ask, answered from the item.',
    risks: [...teacherRisks, ...risks].slice(0, MAX_RISKS),
  };
}

export interface PlanCollectorArgs {
  ollama: OllamaClient;
  model: string;
  description: string;
  datasetKind: DatasetKind;
  urls: string[];
  feedback: string[];
  previousPlan: CollectorPlan | null;
  search(query: string, limit: number): Promise<HfDatasetHit[]>;
  signal?: AbortSignal;
  onStep?(detail: string): void;
}

/** keywords → HF search → validated teacher plan. Throws when the teacher can't produce a usable plan. */
export async function planCollector(args: PlanCollectorArgs): Promise<CollectorPlan> {
  args.onStep?.('Choosing search keywords');
  const keywords = await extractKeywords(args.ollama, args.model, args.description, args.signal);
  args.onStep?.(`Searching Hugging Face for ${keywords.map((k) => `"${k}"`).join(', ')}`);
  const { hits, error } = await searchHfDatasets(args.search, keywords, args.signal);
  args.onStep?.(`Planning sources with ${args.model}`);
  const messages = buildPlanMessages({
    description: args.description,
    datasetKind: args.datasetKind,
    urls: args.urls,
    hits,
    hfError: error,
    feedback: args.feedback,
    previousPlan: args.previousPlan,
  });
  const ctx: PlanValidationContext = { hits, hfUnverified: error !== null, urls: args.urls, description: args.description };
  return chatJson(args.ollama, args.model, messages, PLAN_SCHEMA, {
    signal: args.signal,
    temperature: 0.3,
    numCtx: 16384,
    numPredict: 3000,
    validate: (value) => validatePlan(value, ctx),
  });
}
