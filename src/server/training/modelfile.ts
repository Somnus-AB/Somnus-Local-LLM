import fsp from 'node:fs/promises';
import path from 'node:path';
import type { ChatExample } from '../../shared/protocol';
import { examplePrompt, exampleResponse, loadTrainingExamples, toChatExample } from './datasets';
import { evaluateModel, type EvalItem } from './evaluate';
import { chatJson, forgetModelInfo } from './llm';
import { withLatestTag } from './ollamaOps';
import type { JobContext, JobRunner } from './types';
import { isAbortError, isPlainObject, jaccard, normalizeForDedupe, seededShuffle, tokenSet, truncateText } from './util';

/**
 * "Specialize — instant" (SPEC-PHASE3.md §5.2 "modelfile.ts"): the teacher writes a system prompt from the
 * objective / datasets, ≤ 12 diverse few-shot examples are picked, and `ollama create <name> -f Modelfile` builds a
 * new Ollama model on top of an installed base. A quick judge evaluation compares base and result.
 */

export interface FewShotPair {
  user: string;
  assistant: string;
}

export interface FewShotOptions {
  /** default 12 */
  max?: number;
  /** per pair (user + assistant), default 2000 */
  maxPairChars?: number;
  /** all pairs together, default 16000 (~4.5k tokens) */
  totalChars?: number;
}

/**
 * Picks diverse, length-bounded few-shot pairs (first user turn + its reply) by farthest-point sampling on word
 * sets, starting with the pair closest to the median length. Deterministic.
 */
export function pickFewShotExamples(examples: ChatExample[], opts: FewShotOptions = {}): FewShotPair[] {
  const max = opts.max ?? 12;
  const maxPairChars = opts.maxPairChars ?? 2000;
  const totalChars = opts.totalChars ?? 16_000;
  const seen = new Set<string>();
  let candidates: (FewShotPair & { words: Set<string>; size: number })[] = [];
  for (const ex of examples) {
    const user = examplePrompt(ex).trim();
    const assistant = exampleResponse(ex)?.trim() ?? '';
    if (!user || !assistant) continue;
    const size = user.length + assistant.length;
    if (size > maxPairChars) continue;
    const key = normalizeForDedupe(user);
    if (seen.has(key)) continue;
    seen.add(key);
    candidates.push({ user, assistant, words: tokenSet(`${user} ${assistant}`), size });
  }
  if (candidates.length > 400) candidates = seededShuffle(candidates, 7).slice(0, 400);
  if (candidates.length === 0 || max <= 0) return [];
  const sizes = candidates.map((c) => c.size).sort((a, b) => a - b);
  const median = sizes[Math.floor(sizes.length / 2)];
  const selected: typeof candidates = [];
  let used = 0;
  let first = candidates[0];
  for (const c of candidates) if (Math.abs(c.size - median) < Math.abs(first.size - median)) first = c;
  if (first.size <= totalChars) {
    selected.push(first);
    used += first.size;
  }
  const remaining = candidates.filter((c) => c !== first);
  const minDistance = new Map(remaining.map((c) => [c, selected.length ? 1 - jaccard(c.words, first.words) : 1]));
  while (selected.length < max && remaining.length > 0) {
    let bestIdx = -1;
    let bestScore = -1;
    for (let i = 0; i < remaining.length; i++) {
      const c = remaining[i];
      if (used + c.size > totalChars) continue;
      const d = minDistance.get(c) ?? 1;
      if (d > bestScore || (d === bestScore && bestIdx >= 0 && c.size < remaining[bestIdx].size)) {
        bestScore = d;
        bestIdx = i;
      }
    }
    if (bestIdx < 0) break;
    const [picked] = remaining.splice(bestIdx, 1);
    selected.push(picked);
    used += picked.size;
    for (const c of remaining) minDistance.set(c, Math.min(minDistance.get(c) ?? 1, 1 - jaccard(c.words, picked.words)));
  }
  return selected.map(({ user, assistant }) => ({ user, assistant }));
}

const ZWSP = '​';

/** A Modelfile triple-quoted value; `"""` inside the text and quotes touching the delimiters are broken up. */
export function modelfileQuote(text: string): string {
  let body = text.replace(/\r\n/g, '\n').replace(/"""/g, `""${ZWSP}"`);
  if (body.startsWith('"')) body = ZWSP + body;
  if (body.endsWith('"')) body += ZWSP;
  return `"""${body}"""`;
}

function modelfileArg(value: string): string {
  return /[\s"#]/.test(value) ? `"${value.replace(/\\/g, '\\\\').replace(/"/g, '\\"')}"` : value;
}

export interface ModelfileSpec {
  /** Ollama model name, or a path relative to the Modelfile's folder (e.g. "./merged", "./model-f16.gguf") */
  from: string;
  system?: string | null;
  messages?: FewShotPair[];
  parameters?: [string, string | number][];
  template?: string | null;
}

export function buildModelfile(spec: ModelfileSpec): string {
  const lines = [`FROM ${modelfileArg(spec.from)}`];
  if (spec.template) lines.push(`TEMPLATE ${modelfileQuote(spec.template)}`);
  for (const [key, value] of spec.parameters ?? []) {
    lines.push(`PARAMETER ${key} ${typeof value === 'number' ? String(value) : modelfileArg(value)}`);
  }
  if (spec.system?.trim()) lines.push(`SYSTEM ${modelfileQuote(spec.system.trim())}`);
  for (const m of spec.messages ?? []) {
    lines.push(`MESSAGE user ${modelfileQuote(m.user)}`);
    lines.push(`MESSAGE assistant ${modelfileQuote(m.assistant)}`);
  }
  return `${lines.join('\n')}\n`;
}

/** Teacher-written system prompt for a specialized model. */
export async function writeSystemPrompt(
  ctx: Pick<JobContext, 'ollama' | 'signal'>,
  teacher: string,
  args: { name: string; purpose: string; draft: string; examples: FewShotPair[] },
): Promise<string> {
  const shots = args.examples
    .slice(0, 6)
    .map((e, i) => `Example ${i + 1}\nUser: ${truncateText(e.user, 600)}\nAssistant: ${truncateText(e.assistant, 900)}`)
    .join('\n\n');
  const content = [
    `Write the system prompt for a specialized assistant model called "${args.name}".`,
    args.purpose ? `Purpose:\n${truncateText(args.purpose, 3000)}` : '',
    args.draft ? `The user's draft system prompt (keep its intent and every concrete requirement):\n${truncateText(args.draft, 4000)}` : '',
    shots ? `Conversations the model should imitate (style, format, depth, tone):\n${shots}` : '',
    'Requirements: second person ("You are …"), concrete instructions on role, domain, answer format, tone, level of detail and what to avoid; at most 300 words; do not mention the examples or this request.',
    'Reply as JSON: {"system_prompt": "…"}.',
  ]
    .filter(Boolean)
    .join('\n\n');
  return chatJson(
    ctx.ollama,
    teacher,
    [{ role: 'user', content }],
    { type: 'object', properties: { system_prompt: { type: 'string' } }, required: ['system_prompt'] },
    {
      signal: ctx.signal,
      temperature: 0.3,
      validate: (v) =>
        isPlainObject(v) && typeof v.system_prompt === 'string' && v.system_prompt.trim().length >= 20 ? v.system_prompt.trim().slice(0, 8000) : null,
    },
  );
}

export const runModelfileJob: JobRunner = async (ctx) => {
  const { config } = ctx.job;
  ctx.setPhase('preparing', `Checking ${config.baseModel}`, null);
  const models = await ctx.models();
  const base = models.find((m) => m.name === config.baseModel || m.name === withLatestTag(config.baseModel));
  if (!base) throw new Error(`The base model "${config.baseModel}" is not installed in Ollama.`);
  if (base.isCloud) throw new Error(`"${base.name}" is a cloud model. Specialize needs a local Ollama model as the base.`);

  const { chat, preference } = await loadTrainingExamples(ctx.datasets, config.datasetIds);
  const all = [...chat, ...preference.map(toChatExample)];
  let evalExamples: ChatExample[] = [];
  let pool = all;
  if (config.evalDatasetId) {
    const evalData = await loadTrainingExamples(ctx.datasets, [config.evalDatasetId]);
    evalExamples = [...evalData.chat, ...evalData.preference.map(toChatExample)].slice(0, 8);
  } else if (all.length >= 10) {
    const shuffled = seededShuffle(all, 11);
    const n = Math.min(8, Math.floor(all.length * 0.2));
    evalExamples = shuffled.slice(0, n);
    pool = shuffled.slice(n);
  }
  ctx.log(`Base model ${base.name} · ${all.length} examples (${evalExamples.length} held out for the quick evaluation).`);
  const fewShot = pickFewShotExamples(pool);
  ctx.log(`Picked ${fewShot.length} few-shot example${fewShot.length === 1 ? '' : 's'}.`);

  const teachers = await ctx.suggestTeachers().catch(() => [] as string[]);
  const teacher = config.rl?.teacherModel?.trim() || teachers.find((t) => !t.endsWith(':cloud')) || teachers[0] || base.name;
  const datasets = config.datasetIds.map((id) => ctx.datasets.get(id)).filter((d) => !!d);
  const purpose = [config.rl?.objective ?? '', ...datasets.map((d) => `${d!.name}${d!.description ? ` — ${d!.description}` : ''}`)].filter(Boolean).join('\n');
  let system = config.systemPrompt.trim();
  if (fewShot.length > 0 || purpose) {
    ctx.setPhase('generating', `Writing the system prompt with ${teacher}`, 0.2);
    try {
      system = await writeSystemPrompt(ctx, teacher, { name: config.name, purpose, draft: config.systemPrompt.trim(), examples: fewShot });
      ctx.log(`System prompt:\n${system}`);
    } catch (err) {
      if (isAbortError(err) || ctx.signal.aborted) throw err;
      ctx.log(`The teacher could not write a system prompt (${(err as Error).message}); ${system ? 'using yours' : 'continuing without one'}.`);
    }
  }
  if (!system && fewShot.length === 0) throw new Error('Nothing to specialize: add a system prompt or a dataset with examples.');

  const text = buildModelfile({ from: base.name, system, messages: fewShot, parameters: [['num_ctx', 8192]] });
  await fsp.mkdir(ctx.dir, { recursive: true });
  await fsp.writeFile(path.join(ctx.dir, 'Modelfile'), text, 'utf8');
  ctx.setPhase('importing', `ollama create ${config.name}`, 0.5);
  await ctx.ops.create({ name: config.name, cwd: ctx.dir, signal: ctx.signal, onLog: (line) => ctx.log(line) });
  forgetModelInfo(ctx.ollama, config.name);
  forgetModelInfo(ctx.ollama, withLatestTag(config.name));
  ctx.job.outputModel = config.name;
  ctx.changed();

  if (evalExamples.length > 0) {
    const items: EvalItem[] = evalExamples.map((ex) => ({ prompt: examplePrompt(ex), reference: exampleResponse(ex), rubric: null }));
    ctx.setPhase('evaluating', `Quick evaluation on ${items.length} prompts (judge ${teacher})`, 0.7);
    try {
      const before = await evaluateModel({ ollama: ctx.ollama, model: base.name, judgeModel: teacher, items, signal: ctx.signal });
      ctx.job.evals.push({ label: 'baseline', model: base.name, score: before.score, at: Date.now() });
      ctx.changed();
      ctx.setProgress(0.85, `Baseline ${base.name}: ${before.score}`);
      const after = await evaluateModel({ ollama: ctx.ollama, model: config.name, judgeModel: teacher, items, signal: ctx.signal });
      ctx.job.evals.push({ label: 'final', model: config.name, score: after.score, at: Date.now() });
      ctx.changed();
      ctx.log(`Quick evaluation: ${base.name} ${before.score} → ${config.name} ${after.score}.`);
    } catch (err) {
      if (isAbortError(err) || ctx.signal.aborted) throw err;
      ctx.log(`The quick evaluation was skipped: ${(err as Error).message}`);
    }
  }
  ctx.setPhase('done', `Created ${config.name}`, 1);
};
