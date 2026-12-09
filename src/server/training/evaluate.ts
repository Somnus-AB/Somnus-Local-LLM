import type { CompareResult } from '../../shared/protocol';
import type { OllamaClient } from '../ollama/types';
import { teacherAnswer } from './datasets';
import { chatJson, chatText, type LlmMessage } from './llm';
import { isAbortError, isPlainObject, mapLimit, round1, throwIfAborted, truncateText } from './util';

/**
 * Shared scoring (SPEC-PHASE3.md §5.2 "evaluate.ts"): student answers, judge grading against a reference answer +
 * rubric (0–10 → mean × 10), sample rewards (0–100) for RL, and side-by-side model comparison for /compare.
 */

export interface EvalItem {
  prompt: string;
  /** reference answer (teacher-written or from the data) */
  reference: string | null;
  /** what a perfect answer must contain */
  rubric: string | null;
}

export interface EvalResult {
  prompt: string;
  answer: string;
  /** 0–10; null when the answer could not be produced or graded */
  score: number | null;
  reason: string;
}

export interface AnswerOptions {
  system?: string;
  temperature?: number;
  numPredict?: number;
  numCtx?: number;
  signal?: AbortSignal;
}

export async function studentAnswer(ollama: OllamaClient, model: string, prompt: string, opts: AnswerOptions = {}): Promise<string> {
  const messages: LlmMessage[] = [];
  if (opts.system?.trim()) messages.push({ role: 'system', content: opts.system.trim() });
  messages.push({ role: 'user', content: prompt });
  return chatText(ollama, model, messages, {
    signal: opts.signal,
    temperature: opts.temperature ?? 0.2,
    numPredict: opts.numPredict ?? 1024,
    numCtx: opts.numCtx ?? 4096,
  });
}

/** A judge's number on the requested scale; 0–100 replies to a 0–10 question are rescaled. */
export function normalizeJudgeScore(value: unknown, max: 10 | 100): number | null {
  const n = typeof value === 'number' ? value : typeof value === 'string' && value.trim() ? Number(value) : Number.NaN;
  if (!Number.isFinite(n) || n < 0) return null;
  if (max === 10 && n > 10) return n <= 100 ? n / 10 : null;
  if (n > max) return null;
  return n;
}

const JUDGE_SYSTEM =
  'You are a strict, fair expert grader. Judge correctness first, then completeness, clarity and following the request. Never reward length for its own sake. Reply with JSON only.';

function gradingContext(item: EvalItem, objective?: string | null): string {
  return [
    objective?.trim() ? `Skill being evaluated: ${objective.trim()}` : '',
    `Request:\n<<<\n${truncateText(item.prompt, 6000)}\n>>>`,
    item.reference ? `Reference answer (a very good answer):\n<<<\n${truncateText(item.reference, 6000)}\n>>>` : '',
    item.rubric ? `Rubric:\n${truncateText(item.rubric, 2000)}` : '',
  ]
    .filter(Boolean)
    .join('\n\n');
}

/** Grades an answer 0–10 against the reference + rubric. */
export async function judgeAnswer(
  ollama: OllamaClient,
  judgeModel: string,
  item: EvalItem,
  answer: string,
  opts: { signal?: AbortSignal; objective?: string | null } = {},
): Promise<{ score: number; reason: string }> {
  if (!answer.trim()) return { score: 0, reason: 'Empty answer.' };
  const schema = {
    type: 'object',
    properties: { reason: { type: 'string' }, score: { type: 'number', minimum: 0, maximum: 10 } },
    required: ['reason', 'score'],
  };
  const content = `${gradingContext(item, opts.objective)}\n\nAnswer to grade:\n<<<\n${truncateText(answer, 8000)}\n>>>\n\nGive a score from 0 to 10 (10 = at least as good as the reference, 5 = partly correct or incomplete, 0 = wrong or off-topic). Reply as JSON: {"reason": "one or two sentences", "score": number}.`;
  return chatJson(
    ollama,
    judgeModel,
    [
      { role: 'system', content: JUDGE_SYSTEM },
      { role: 'user', content },
    ],
    schema,
    {
      signal: opts.signal,
      temperature: 0,
      numCtx: 8192,
      validate: (v) => {
        if (!isPlainObject(v)) return null;
        const score = normalizeJudgeScore(v.score, 10);
        return score === null ? null : { score, reason: typeof v.reason === 'string' ? v.reason.trim() : '' };
      },
    },
  );
}

/** Reward 0–100 for one student sample (RL). */
export async function rewardSample(
  ollama: OllamaClient,
  judgeModel: string,
  args: { objective: string; item: EvalItem; answer: string },
  opts: { signal?: AbortSignal } = {},
): Promise<number> {
  if (!args.answer.trim()) return 0;
  const schema = {
    type: 'object',
    properties: { reason: { type: 'string' }, score: { type: 'number', minimum: 0, maximum: 100 } },
    required: ['reason', 'score'],
  };
  const content = `${gradingContext(args.item, args.objective)}\n\nCandidate answer:\n<<<\n${truncateText(args.answer, 8000)}\n>>>\n\nScore the candidate from 0 to 100 (100 = excellent and fully correct, 70 = good with minor issues, 40 = partly correct, 0 = wrong, harmful or off-topic). Reply as JSON: {"reason": "short", "score": number}.`;
  const res = await chatJson(
    ollama,
    judgeModel,
    [
      { role: 'system', content: JUDGE_SYSTEM },
      { role: 'user', content },
    ],
    schema,
    {
      signal: opts.signal,
      temperature: 0,
      numCtx: 8192,
      validate: (v) => (isPlainObject(v) ? normalizeJudgeScore(v.score, 100) : null),
    },
  );
  return Math.round(res * 10) / 10;
}

/** Teacher reference answer (unless given) + a short grading rubric for one held-out prompt. */
export async function buildEvalItem(
  ollama: OllamaClient,
  teacher: string,
  prompt: string,
  opts: { objective: string; reference?: string | null; signal?: AbortSignal },
): Promise<EvalItem> {
  const reference = opts.reference?.trim() ? opts.reference.trim() : await teacherAnswer(ollama, teacher, prompt, { signal: opts.signal });
  const schema = { type: 'object', properties: { rubric: { type: 'string' } }, required: ['rubric'] };
  let rubric: string | null = null;
  try {
    rubric = await chatJson(
      ollama,
      teacher,
      [
        {
          role: 'user',
          content: `Skill: ${opts.objective}\n\nRequest:\n<<<\n${truncateText(prompt, 6000)}\n>>>\n\nWrite a concise grading rubric (3–6 short bullet points): what a perfect answer must contain and the most likely mistakes. Reply as JSON: {"rubric": "- …\\n- …"}.`,
        },
      ],
      schema,
      {
        signal: opts.signal,
        temperature: 0.2,
        validate: (v) => (isPlainObject(v) && typeof v.rubric === 'string' && v.rubric.trim().length >= 10 ? v.rubric.trim() : null),
      },
    );
  } catch (err) {
    if (isAbortError(err)) throw err;
    rubric = null;
  }
  return { prompt, reference: reference || null, rubric };
}

export function mean(values: number[]): number | null {
  if (values.length === 0) return null;
  return values.reduce((a, b) => a + b, 0) / values.length;
}

export interface EvaluateOptions {
  ollama: OllamaClient;
  model: string;
  judgeModel: string;
  items: EvalItem[];
  objective?: string | null;
  system?: string;
  signal?: AbortSignal;
  /** parallel requests (default 2) */
  concurrency?: number;
  onProgress?(done: number, total: number): void;
}

/** Answers every item with `model`, grades with the judge; score = mean(0–10) × 10 (one decimal). */
export async function evaluateModel(opts: EvaluateOptions): Promise<{ score: number; results: EvalResult[]; failed: number }> {
  if (opts.items.length === 0) throw new Error('There are no evaluation prompts.');
  let done = 0;
  let lastError = '';
  const results = await mapLimit(
    opts.items,
    Math.max(1, opts.concurrency ?? 2),
    async (item): Promise<EvalResult> => {
      throwIfAborted(opts.signal);
      let answer = '';
      try {
        answer = await studentAnswer(opts.ollama, opts.model, item.prompt, { system: opts.system, signal: opts.signal });
      } catch (err) {
        if (isAbortError(err) || opts.signal?.aborted) throw err;
        lastError = (err as Error).message;
        done++;
        opts.onProgress?.(done, opts.items.length);
        return { prompt: item.prompt, answer: '', score: null, reason: `No answer: ${lastError}` };
      }
      let result: EvalResult;
      try {
        const graded = await judgeAnswer(opts.ollama, opts.judgeModel, item, answer, { signal: opts.signal, objective: opts.objective });
        result = { prompt: item.prompt, answer, score: graded.score, reason: graded.reason };
      } catch (err) {
        if (isAbortError(err) || opts.signal?.aborted) throw err;
        lastError = (err as Error).message;
        result = { prompt: item.prompt, answer, score: null, reason: `Not graded: ${lastError}` };
      }
      done++;
      opts.onProgress?.(done, opts.items.length);
      return result;
    },
    opts.signal,
  );
  const scores = results.map((r) => r.score).filter((s): s is number => s !== null);
  const avg = mean(scores);
  if (avg === null) throw new Error(`Could not evaluate ${opts.model}: ${lastError || 'no answer could be graded'}`);
  return { score: round1(avg * 10), results, failed: results.length - scores.length };
}

export interface CompareOptions {
  ollama: OllamaClient;
  models: string[];
  items: EvalItem[];
  /** null → outputs only, no scores */
  judgeModel: string | null;
  signal?: AbortSignal;
}

/**
 * Side-by-side comparison: each model answers every prompt (one model at a time, so only one is loaded), then the
 * judge scores each output 0–100.
 */
export async function runCompare(opts: CompareOptions): Promise<CompareResult[]> {
  const results: CompareResult[] = opts.items.map((item) => ({ prompt: item.prompt, outputs: opts.models.map((model) => ({ model, text: '', score: null })) }));
  for (let m = 0; m < opts.models.length; m++) {
    const model = opts.models[m];
    for (let i = 0; i < opts.items.length; i++) {
      throwIfAborted(opts.signal);
      try {
        results[i].outputs[m].text = await studentAnswer(opts.ollama, model, opts.items[i].prompt, { signal: opts.signal, numPredict: 1536 });
      } catch (err) {
        if (isAbortError(err) || opts.signal?.aborted) throw err;
        results[i].outputs[m].text = `[error] ${(err as Error).message}`;
      }
    }
  }
  if (opts.judgeModel) {
    for (let i = 0; i < opts.items.length; i++) {
      for (const output of results[i].outputs) {
        throwIfAborted(opts.signal);
        if (output.text.startsWith('[error] ')) continue;
        try {
          const graded = await judgeAnswer(opts.ollama, opts.judgeModel, opts.items[i], output.text, { signal: opts.signal });
          output.score = round1(graded.score * 10);
        } catch (err) {
          if (isAbortError(err) || opts.signal?.aborted) throw err;
          output.score = null;
        }
      }
    }
  }
  return results;
}
