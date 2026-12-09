import fs from 'node:fs';
import fsp from 'node:fs/promises';
import path from 'node:path';
import type {
  ConsoleEntry,
  GlobalSettings,
  ImageDescription,
  ImageRef,
  ReinforceCheck,
  ReinforceCheckResult,
  ReinforceConfig,
  ReinforceScore,
} from '../../shared/protocol';
import type { RunContext } from '../agent/types';
import type { OllamaClient } from '../ollama/types';
import { execShellCommand } from '../tools/command';
import type { ProcessManager } from '../tools/processes';
import { formatSeconds, truncateMiddle } from '../tools/shell';
import { renderFileTree, type Git } from './git';
import { abortError, asObject, asScore, asText, asTextList, callModelJson, isAbortLike, throwIfAborted } from './llm';
import { BROWSER_JUDGE_SCHEMA, buildBrowserJudgePrompt, buildJudgePrompt, judgeSchema, resolveAppUrl } from './prompts';

/**
 * Evaluation of a workspace (SPEC-PHASE3.md §4.2 "evaluating"): the engine — not the model — runs the checks.
 * command → exit code, http → status, browser → page + console errors + screenshot scored by the judge (with a vision
 * description when the judge can't see images), judge → one structured review of all judge checks.
 * Deterministic checks score 100/0; the total is the weighted mean (one decimal).
 */

export const COMMAND_CHECK_TIMEOUT_MS = 5 * 60_000;
export const APP_READY_TIMEOUT_MS = 60_000;
export const HTTP_CHECK_TIMEOUT_MS = 15_000;
/** Model-scored checks (judge/browser) count as passed from this score on. */
export const PASS_SCORE = 70;
const DETAIL_TAIL_BYTES = 2048;
const EXCERPT_BUDGET_BYTES = 12 * 1024;
const EXCERPT_FILE_CHARS = 4000;
const MAX_EXCERPT_FILE_BYTES = 512 * 1024;

// ───────────────────────────── collaborator contracts ─────────────────────────────

/** The subset of browserManager (SPEC-PHASE2 §P4) used by browser checks. */
export interface ReinforceBrowser {
  navigate(sessionId: string, url: string, opts?: { newTab?: boolean; byAgent?: boolean }): Promise<{ url: string; title: string; status: number | null }>;
  screenshot(sessionId: string, opts?: { fullPage?: boolean; selector?: string }): Promise<{ data: Buffer; width: number; height: number; url: string }>;
  snapshot(sessionId: string, maxChars?: number): Promise<string>;
  consoleEntries(sessionId: string, opts?: { onlyNew?: boolean; level?: 'error' | 'warning' | 'all' }): ConsoleEntry[];
  closeSession(sessionId: string): Promise<void>;
}

/** The parts of a RunContext the vision router needs (vision/router.ts VisionContext). */
export type ReinforceVisionContext = Pick<RunContext, 'ollama' | 'settings' | 'signal'>;

/** vision/images.ts saveImage + vision/router.ts describeImages (SPEC-PHASE2 §P5). */
export interface ReinforceVision {
  saveImage(img: { data: Buffer | string; mimeType: string; source: ImageRef['source']; origin?: string | null }): Promise<ImageRef>;
  describeImages(ctx: ReinforceVisionContext, images: ImageRef[], opts: { question?: string | null; context: string }): Promise<ImageDescription[]>;
}

export type ReinforceProcesses = Pick<ProcessManager, 'start' | 'get' | 'waitFor' | 'waitForQuiet' | 'readOutput' | 'stop'>;

export interface EvaluationEnv {
  config: ReinforceConfig;
  settings: GlobalSettings;
  ollama: OllamaClient;
  judgeModel: string;
  git: Git;
  /** Commit the run started from (diff base for the judge) */
  baseCommit: string | null;
  processes: ReinforceProcesses;
  browser: ReinforceBrowser | null;
  vision: ReinforceVision | null;
  /** Session id used for the app process and the browser context */
  sessionId: string;
  signal: AbortSignal;
  /** Context handed to describeImages (ollama, settings, abort signal) */
  visionContext(): ReinforceVisionContext;
  /** Returns a reason when a command must not run (command guard) */
  guardCommand?(command: string): Promise<string | null>;
  onProgress?(detail: string): void;
  /** Reports the id of the app process while it runs (null once stopped) */
  onAppProcess?(processId: string | null): void;
  commandTimeoutMs?: number;
  appReadyTimeoutMs?: number;
  /** Time to let a page run its scripts before reading console errors (default 1500 ms) */
  settleMs?: number;
}

export interface EvaluationResult {
  score: ReinforceScore;
  screenshots: ImageRef[];
}

// ───────────────────────────── small helpers ─────────────────────────────

function errorText(err: unknown): string {
  if (err instanceof Error) {
    const cause = (err as Error & { cause?: { code?: string; message?: string } }).cause;
    if (cause && (cause.code || cause.message)) return `${err.message} (${cause.code ?? cause.message})`;
    return err.message;
  }
  return String(err);
}

function round1(n: number): number {
  return Math.round(n * 10) / 10;
}

function sleep(ms: number, signal: AbortSignal): Promise<void> {
  return new Promise((resolve) => {
    if (signal.aborted) return resolve();
    const timer = setTimeout(done, ms);
    function done() {
      clearTimeout(timer);
      signal.removeEventListener('abort', done);
      resolve();
    }
    signal.addEventListener('abort', done, { once: true });
  });
}

/** The last ≤ maxBytes of text, starting at a line boundary when possible. */
export function tailText(text: string, maxBytes = DETAIL_TAIL_BYTES): string {
  const t = text.replace(/\s+$/, '');
  if (Buffer.byteLength(t, 'utf8') <= maxBytes) return t;
  let s = t.slice(-maxBytes);
  while (Buffer.byteLength(s, 'utf8') > maxBytes) s = s.slice(Math.max(1, Math.ceil((Buffer.byteLength(s, 'utf8') - maxBytes) / 4)));
  const nl = s.indexOf('\n');
  if (nl >= 0 && nl < 200) s = s.slice(nl + 1);
  return `…\n${s}`;
}

function lastMeaningfulLine(text: string): string {
  const lines = text
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter((l) => l && l !== '…');
  const line = lines[lines.length - 1] ?? '';
  return line.length > 200 ? `${line.slice(0, 199)}…` : line;
}

export function detectImageMime(buf: Buffer): string {
  if (buf.length >= 4 && buf[0] === 0x89 && buf[1] === 0x50 && buf[2] === 0x4e && buf[3] === 0x47) return 'image/png';
  if (buf.length >= 3 && buf[0] === 0xff && buf[1] === 0xd8 && buf[2] === 0xff) return 'image/jpeg';
  if (buf.length >= 12 && buf.toString('ascii', 0, 4) === 'RIFF' && buf.toString('ascii', 8, 12) === 'WEBP') return 'image/webp';
  if (buf.length >= 4 && buf.toString('ascii', 0, 4) === 'GIF8') return 'image/gif';
  return 'image/png';
}

/** "/regex/flags" → RegExp, other text → case-insensitive substring, empty → null. */
export function parseReadyPattern(pattern: string | null): string | RegExp | null {
  if (!pattern || !pattern.trim()) return null;
  const m = /^\/([\s\S]+)\/([a-z]*)$/.exec(pattern.trim());
  if (m) {
    try {
      return new RegExp(m[1], m[2].replace(/[gy]/g, ''));
    } catch {
      return pattern;
    }
  }
  return pattern;
}

export function formatConsoleEntry(e: ConsoleEntry): string {
  const where = e.url ? ` (${e.url}${e.line !== null && e.line !== undefined ? `:${e.line}` : ''})` : '';
  return `[${e.level}] ${e.text}${where}`;
}

const EMPTY_IGNORED = new Set(['.git', '.gitignore', '.localclaude', 'desktop.ini', 'thumbs.db', '.ds_store']);

/** True when the folder has nothing but git/LocalClaude bookkeeping. */
export async function isWorkspaceEmpty(dir: string): Promise<boolean> {
  try {
    const entries = await fsp.readdir(dir);
    return entries.every((name) => EMPTY_IGNORED.has(name.toLowerCase()));
  } catch {
    return true;
  }
}

/** Weighted mean of check scores (0–100, one decimal). All-zero weights → plain mean. */
export function computeTotal(results: readonly ReinforceCheckResult[], checks: readonly ReinforceCheck[]): number {
  if (!results.length) return 0;
  const weights = new Map(checks.map((c) => [c.id, Math.max(0, Number.isFinite(c.weight) ? c.weight : 1)]));
  let weightSum = 0;
  let weighted = 0;
  for (const r of results) {
    const w = weights.get(r.checkId) ?? 1;
    weightSum += w;
    weighted += w * r.score;
  }
  if (weightSum <= 0) return round1(results.reduce((s, r) => s + r.score, 0) / results.length);
  return round1(weighted / weightSum);
}

/** Every command check of the config passed in this score (vacuously true without command checks). */
export function commandChecksPass(score: ReinforceScore | null, checks: readonly ReinforceCheck[]): boolean {
  const commands = checks.filter((c) => c.kind === 'command');
  if (!commands.length) return true;
  if (!score) return false;
  const byId = new Map(score.results.map((r) => [r.checkId, r]));
  return commands.every((c) => byId.get(c.id)?.passed === true);
}

async function urlResponds(url: string, signal: AbortSignal): Promise<boolean> {
  try {
    const res = await fetch(url, { signal: AbortSignal.any([signal, AbortSignal.timeout(3000)]), redirect: 'manual' });
    await res.body?.cancel().catch(() => undefined);
    return true;
  } catch {
    return false;
  }
}

/** Polls `url` until it answers (any HTTP status), the process exits, the time is up or the signal aborts. */
export async function waitForUrl(
  url: string,
  timeoutMs: number,
  signal: AbortSignal,
  exited: () => boolean,
): Promise<'matched' | 'timeout' | 'exited' | 'aborted'> {
  const deadline = Date.now() + timeoutMs;
  for (;;) {
    if (signal.aborted) return 'aborted';
    if (await urlResponds(url, signal)) return 'matched';
    if (signal.aborted) return 'aborted';
    if (exited()) return 'exited';
    if (Date.now() >= deadline) return 'timeout';
    await sleep(500, signal);
  }
}

async function readBodyHead(res: Response, maxChars: number): Promise<string> {
  if (!res.body) return '';
  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let text = '';
  try {
    while (text.length < maxChars) {
      const { done, value } = await reader.read();
      if (done) break;
      text += decoder.decode(value, { stream: true });
    }
  } finally {
    await reader.cancel().catch(() => undefined);
  }
  return text.length > maxChars ? `${text.slice(0, maxChars)}…` : text;
}

// ───────────────────────────── check runners ─────────────────────────────

function result(check: ReinforceCheck, passed: boolean | null, score: number, detail: string): ReinforceCheckResult {
  return { checkId: check.id, label: check.label, passed, score, detail };
}

async function runCommandCheck(env: EvaluationEnv, check: ReinforceCheck): Promise<ReinforceCheckResult> {
  const command = (check.command ?? '').trim();
  if (!command) return result(check, false, 0, 'Not run: the check has no command.');
  const blocked = env.guardCommand ? await env.guardCommand(command) : null;
  if (blocked) return result(check, false, 0, `Not run: ${blocked}`);
  const timeoutMs = env.commandTimeoutMs ?? COMMAND_CHECK_TIMEOUT_MS;
  const r = await execShellCommand({
    command,
    cwd: env.config.workspace,
    shell: env.settings.shell,
    timeoutMs,
    signal: env.signal,
  });
  if (r.aborted || env.signal.aborted) throw abortError();
  const passed = !r.timedOut && r.exitCode === 0;
  let header: string;
  if (r.timedOut) header = `Timed out after ${formatSeconds(timeoutMs)} (the process tree was killed).`;
  else if (r.exitCode === null) header = `Could not run the command${r.spawnError ? `: ${r.spawnError}` : r.signal ? ` (terminated by ${r.signal})` : ''}.`;
  else header = `Exit code ${r.exitCode} after ${formatSeconds(r.durationMs)}.`;
  const output = tailText(r.output);
  return result(check, passed, passed ? 100 : 0, `${header}\n${output || '(no output)'}`);
}

async function runHttpCheck(env: EvaluationEnv, check: ReinforceCheck, url: string): Promise<ReinforceCheckResult> {
  const expected = check.expectStatus ?? 200;
  const started = Date.now();
  try {
    const res = await fetch(url, {
      signal: AbortSignal.any([env.signal, AbortSignal.timeout(HTTP_CHECK_TIMEOUT_MS)]),
      redirect: 'follow',
      headers: { 'user-agent': 'Somnus-Reinforce/1.0' },
    });
    const body = await readBodyHead(res, 1500).catch(() => '');
    const passed = res.status === expected;
    const line = `GET ${url} → HTTP ${res.status} (expected ${expected}, ${Date.now() - started} ms).`;
    return result(check, passed, passed ? 100 : 0, passed ? line : `${line}${body.trim() ? `\n${body.trim()}` : ''}`);
  } catch (err) {
    if (env.signal.aborted || (isAbortLike(err) && env.signal.aborted)) throw abortError();
    return result(check, false, 0, `GET ${url} failed: ${errorText(err)}`);
  }
}

interface BrowserCheckOutcome {
  result: ReinforceCheckResult;
  screenshots: ImageRef[];
  note: string | null;
  summary: string;
  issues: string[];
}

async function runBrowserCheck(env: EvaluationEnv, check: ReinforceCheck, url: string): Promise<BrowserCheckOutcome> {
  const empty = (r: ReinforceCheckResult, issues: string[] = []): BrowserCheckOutcome => ({ result: r, screenshots: [], note: null, summary: '', issues });
  if (!env.browser) return empty(result(check, null, 0, 'Not run: browser tools are not available.'));
  const browser = env.browser;
  const sid = env.sessionId;
  const navStartedAt = Date.now();
  env.onProgress?.(`Opening ${url}`);
  let nav: { url: string; title: string; status: number | null };
  try {
    nav = await browser.navigate(sid, url, { byAgent: true });
  } catch (err) {
    if (env.signal.aborted) throw abortError();
    const message = errorText(err);
    return empty(result(check, false, 0, `Could not open ${url}: ${message}`), [`${check.label}: the page could not be opened (${message}).`]);
  }
  await sleep(env.settleMs ?? 1500, env.signal);
  throwIfAborted(env.signal);

  let errors: string[] = [];
  try {
    errors = browser
      .consoleEntries(sid, { level: 'all' })
      .filter((e) => (e.level === 'error' || e.level === 'pageerror' || e.level === 'network') && e.timestamp >= navStartedAt - 50)
      .map(formatConsoleEntry);
  } catch {
    errors = [];
  }
  let snapshot = '';
  try {
    snapshot = await browser.snapshot(sid, 4000);
  } catch {
    snapshot = '';
  }
  let shot: { data: Buffer; width: number; height: number; url: string } | null = null;
  try {
    shot = await browser.screenshot(sid);
  } catch (err) {
    if (env.signal.aborted) throw abortError();
    shot = null;
  }
  throwIfAborted(env.signal);

  let ref: ImageRef | null = null;
  if (shot && env.vision) {
    try {
      ref = await env.vision.saveImage({ data: shot.data, mimeType: detectImageMime(shot.data), source: 'browser', origin: nav.url });
    } catch {
      ref = null;
    }
  }

  let judgeCanSee = false;
  try {
    judgeCanSee = Boolean((await env.ollama.getModel(env.judgeModel))?.capabilities.vision);
  } catch {
    judgeCanSee = false;
  }
  const useImage = Boolean(shot) && judgeCanSee;
  let description: string | null = null;
  if (shot && !useImage && ref && env.vision) {
    env.onProgress?.(`Looking at the screenshot of ${nav.url}`);
    try {
      const descriptions = await env.vision.describeImages(env.visionContext(), [ref], {
        question: check.rubric ?? null,
        context: `Screenshot of ${nav.url} (page title "${nav.title}") taken by an automated evaluator of a web app that is being built.`,
      });
      description = descriptions.map((d) => d.text).join('\n\n').trim() || null;
    } catch (err) {
      if (env.signal.aborted || isAbortLike(err)) throw abortError();
      description = null;
    }
  }

  env.onProgress?.(`Scoring ${check.label}`);
  const prompt = buildBrowserJudgePrompt({
    config: env.config,
    check,
    requestedUrl: url,
    finalUrl: nav.url,
    title: nav.title,
    status: nav.status,
    consoleErrors: errors,
    snapshot,
    description,
    hasImage: useImage,
  });
  const verdict = await callModelJson({
    ollama: env.ollama,
    model: env.judgeModel,
    system: prompt.system,
    user: prompt.user,
    schema: BROWSER_JUDGE_SCHEMA as unknown as Record<string, unknown>,
    images: useImage && shot ? [shot.data.toString('base64')] : undefined,
    keepAlive: env.settings.keepAlive,
    numCtx: 16384,
    signal: env.signal,
    validate: (value) => {
      const o = asObject(value);
      const score = asScore(o.score);
      if (score === null) throw new Error('"score" must be a number from 0 to 100');
      return { score, summary: asText(o.summary, 2000), issues: asTextList(o.issues, 10, 400) };
    },
  });

  const lines = [
    `${nav.title ? `"${nav.title}" — ` : ''}${nav.url}${nav.status !== null ? ` (HTTP ${nav.status})` : ''}`,
    verdict.summary,
    errors.length ? `Console errors (${errors.length}):\n${errors.slice(0, 5).join('\n')}` : 'No console errors.',
  ];
  if (!shot) lines.push('No screenshot could be taken.');
  return {
    result: result(check, verdict.score >= PASS_SCORE, verdict.score, truncateMiddle(lines.filter(Boolean).join('\n'), 4000, 0.6)),
    screenshots: ref ? [ref] : [],
    note: `${check.label} — ${nav.url}${nav.title ? ` ("${nav.title}")` : ''}: ${description ?? verdict.summary}${
      errors.length ? `\nConsole errors: ${errors.slice(0, 5).join(' | ')}` : ''
    }`,
    summary: verdict.summary ? `${check.label}: ${verdict.summary}` : '',
    issues: [
      ...errors.slice(0, 3).map((e) => `${check.label}: console ${e}`),
      ...verdict.issues.map((i) => `${check.label}: ${i}`),
    ],
  };
}

const KEY_FILES = [
  'README.md',
  'package.json',
  'index.html',
  'pyproject.toml',
  'requirements.txt',
  'main.py',
  'app.py',
  'index.js',
  'src/main.ts',
  'src/main.tsx',
  'src/main.js',
  'src/index.ts',
  'src/index.js',
  'src/App.tsx',
  'src/App.jsx',
  'src/app.py',
];
const SKIP_EXCERPT =
  /(^|\/)(package-lock\.json|yarn\.lock|pnpm-lock\.yaml|poetry\.lock|Cargo\.lock|composer\.lock)$|\.(png|jpe?g|gif|webp|ico|bmp|svg|woff2?|ttf|otf|eot|mp[34]|wav|webm|zip|gz|tgz|7z|rar|pdf|exe|dll|so|dylib|bin|class|jar|pyc|map|lock|sqlite|db)$|\.min\.(js|css)$/i;

/** Up to 12 KB of excerpts: changed files first, then well-known entry files. */
export async function collectExcerpts(workspace: string, changed: readonly string[], allFiles: readonly string[]): Promise<string> {
  const lowerAll = new Map(allFiles.map((f) => [f.toLowerCase(), f]));
  const candidates: string[] = [];
  const seen = new Set<string>();
  const add = (rel: string) => {
    const key = rel.toLowerCase();
    if (seen.has(key) || SKIP_EXCERPT.test(rel)) return;
    seen.add(key);
    candidates.push(rel);
  };
  for (const f of changed) add(f);
  for (const k of KEY_FILES) {
    const actual = lowerAll.get(k.toLowerCase());
    if (actual) add(actual);
  }
  const root = path.resolve(workspace);
  const blocks: string[] = [];
  let used = 0;
  for (const rel of candidates.slice(0, 60)) {
    const abs = path.resolve(root, rel);
    if (abs !== root && !abs.startsWith(root + path.sep)) continue;
    let stat: fs.Stats;
    try {
      stat = await fsp.stat(abs);
    } catch {
      continue;
    }
    if (!stat.isFile() || stat.size > MAX_EXCERPT_FILE_BYTES) continue;
    let content: string;
    try {
      const buf = await fsp.readFile(abs);
      if (buf.subarray(0, 8000).includes(0)) continue;
      content = buf.toString('utf8');
    } catch {
      continue;
    }
    const remaining = EXCERPT_BUDGET_BYTES - used;
    if (remaining < 400) break;
    const limit = Math.min(EXCERPT_FILE_CHARS, remaining - 60 - rel.length);
    const body = truncateMiddle(content.replace(/\r\n/g, '\n').trimEnd(), Math.max(200, limit), 0.7);
    const block = `## ${rel.replace(/\\/g, '/')}\n\`\`\`\n${body}\n\`\`\``;
    used += Buffer.byteLength(block, 'utf8') + 2;
    blocks.push(block);
  }
  return blocks.join('\n\n');
}

async function runJudgeChecks(
  env: EvaluationEnv,
  judges: readonly ReinforceCheck[],
  deterministic: readonly ReinforceCheckResult[],
  screenshotNotes: readonly string[],
): Promise<{ scores: Record<string, number>; summary: string; issues: string[] }> {
  const ws = env.config.workspace;
  const base = env.baseCommit;
  const [diffStat, files, changed] = await Promise.all([
    base ? env.git.diffStat(ws, base).catch((err) => `(unavailable: ${errorText(err)})`) : Promise.resolve('(no baseline commit)'),
    env.git.listFiles(ws).catch(() => [] as string[]),
    base ? env.git.changedFiles(ws, base).catch(() => [] as string[]) : Promise.resolve([] as string[]),
  ]);
  throwIfAborted(env.signal);
  const excerpts = await collectExcerpts(ws, changed, files);
  const prompt = buildJudgePrompt({
    config: env.config,
    checks: judges,
    diffStat,
    fileTree: renderFileTree(files, 3),
    excerpts,
    results: deterministic,
    screenshotNotes,
  });
  const ids = judges.map((c) => c.id);
  return callModelJson({
    ollama: env.ollama,
    model: env.judgeModel,
    system: prompt.system,
    user: prompt.user,
    schema: judgeSchema(ids),
    keepAlive: env.settings.keepAlive,
    numCtx: Math.max(16384, env.config.contextWindow),
    signal: env.signal,
    validate: (value) => {
      const o = asObject(value);
      const scores: Record<string, number> = {};
      const raw = o.scores;
      if (raw && typeof raw === 'object' && !Array.isArray(raw)) {
        const map = raw as Record<string, unknown>;
        for (const id of ids) {
          const s = asScore(map[id]);
          if (s === null) throw new Error(`"scores" needs a number from 0 to 100 for "${id}"`);
          scores[id] = s;
        }
      } else if (ids.length === 1 && asScore(o.score) !== null) {
        scores[ids[0]] = asScore(o.score)!;
      } else {
        throw new Error(`"scores" must be an object with a score for each of: ${ids.join(', ')}`);
      }
      return { scores, summary: asText(o.summary, 4000), issues: asTextList(o.issues, 20, 400) };
    },
  });
}

// ───────────────────────────── app lifecycle ─────────────────────────────

async function startApp(env: EvaluationEnv): Promise<{ id: string } | { error: string }> {
  const { config } = env;
  const command = (config.appStartCommand ?? '').trim();
  const blocked = env.guardCommand ? await env.guardCommand(command) : null;
  if (blocked) return { error: `The app start command was not run: ${blocked}` };
  const info = env.processes.start({
    sessionId: env.sessionId,
    command,
    cwd: config.workspace,
    name: 'Reinforce app',
    shell: env.settings.shell,
  });
  env.onAppProcess?.(info.id);
  const timeoutMs = env.appReadyTimeoutMs ?? APP_READY_TIMEOUT_MS;
  const stopApp = async () => {
    await env.processes.stop(info.id).catch(() => undefined);
    env.onAppProcess?.(null);
  };
  const outputTail = () => tailText(env.processes.readOutput(info.id, { tailLines: 60 }));
  const isRunning = () => env.processes.get(info.id)?.status === 'running';
  if (info.status !== 'running') {
    const tail = outputTail();
    await stopApp();
    return { error: `The app start command \`${command}\` could not be started.\n${tail}` };
  }

  const matcher = parseReadyPattern(config.appReadyPattern);
  let outcome: string;
  if (matcher !== null) outcome = await env.processes.waitFor(info.id, matcher, timeoutMs, env.signal);
  else if (config.appUrl) outcome = await waitForUrl(config.appUrl, timeoutMs, env.signal, () => !isRunning());
  else outcome = await env.processes.waitForQuiet(info.id, 2000, timeoutMs, env.signal);

  if (outcome === 'aborted' || env.signal.aborted) {
    await stopApp();
    throw abortError();
  }
  if (outcome === 'exited' || !isRunning()) {
    const current = env.processes.get(info.id);
    const tail = outputTail();
    await stopApp();
    const code = current?.exitCode !== null && current?.exitCode !== undefined ? ` with code ${current.exitCode}` : '';
    return { error: `The app start command \`${command}\` exited${code} before the app was ready.\n${tail}` };
  }
  if (outcome === 'timeout' && matcher === null && !config.appUrl) return { id: info.id }; // still logging, but running
  if (outcome === 'timeout') {
    if (config.appUrl && (await urlResponds(config.appUrl, env.signal))) return { id: info.id };
    const tail = outputTail();
    await stopApp();
    const waitingFor = matcher !== null ? ` (waiting for "${config.appReadyPattern}" in its output)` : config.appUrl ? ` (${config.appUrl} did not answer)` : '';
    return { error: `The app did not become ready within ${formatSeconds(timeoutMs)}${waitingFor}.\n${tail}` };
  }
  if (matcher !== null && config.appUrl) {
    // The ready line can appear just before the server accepts connections.
    const reachable = await waitForUrl(config.appUrl, 15_000, env.signal, () => !isRunning());
    if (reachable === 'aborted') {
      await stopApp();
      throw abortError();
    }
  }
  return { id: info.id };
}

// ───────────────────────────── evaluation ─────────────────────────────

function uniqueIssues(issues: readonly string[], max: number): string[] {
  const out: string[] = [];
  const seen = new Set<string>();
  for (const issue of issues) {
    const t = issue.trim();
    const key = t.toLowerCase();
    if (!t || seen.has(key)) continue;
    seen.add(key);
    out.push(t.length > 500 ? `${t.slice(0, 499)}…` : t);
    if (out.length >= max) break;
  }
  return out;
}

/** Runs every check of `env.config` against the workspace as it is now. */
export async function evaluateWorkspace(env: EvaluationEnv): Promise<EvaluationResult> {
  const { config } = env;
  const checks = config.checks;
  const results = new Map<string, ReinforceCheckResult>();
  const screenshots: ImageRef[] = [];
  const screenshotNotes: string[] = [];
  const summaries: string[] = [];
  const modelIssues: string[] = [];
  throwIfAborted(env.signal);

  if (await isWorkspaceEmpty(config.workspace)) {
    return {
      score: {
        total: 0,
        results: checks.map((c) => result(c, null, 0, 'Skipped: the project folder is empty.')),
        judgeSummary: 'The project folder is empty — nothing has been built yet.',
        issues: ['The project has not been created yet.'],
      },
      screenshots,
    };
  }

  for (const check of checks.filter((c) => c.kind === 'command')) {
    throwIfAborted(env.signal);
    env.onProgress?.(`Running check: ${check.label}`);
    results.set(check.id, await runCommandCheck(env, check));
  }

  const web = checks.filter((c) => c.kind === 'http' || c.kind === 'browser');
  if (web.length) {
    let app: { id: string } | null = null;
    try {
      let appFailure: string | null = null;
      if (config.appStartCommand) {
        env.onProgress?.('Starting the app');
        const started = await startApp(env);
        if ('error' in started) appFailure = started.error;
        else app = started;
      }
      for (const check of web) {
        throwIfAborted(env.signal);
        if (appFailure) {
          results.set(check.id, result(check, false, 0, appFailure));
          continue;
        }
        const rawUrl = check.url ?? '';
        if (rawUrl.includes('{appUrl}') && !config.appUrl) {
          results.set(check.id, result(check, false, 0, 'Not run: the check uses {appUrl} but no app URL is configured.'));
          continue;
        }
        const url = resolveAppUrl(rawUrl, config.appUrl);
        if (check.kind === 'http') {
          env.onProgress?.(`Running check: ${check.label}`);
          results.set(check.id, await runHttpCheck(env, check, url));
        } else {
          const outcome = await runBrowserCheck(env, check, url);
          results.set(check.id, outcome.result);
          screenshots.push(...outcome.screenshots);
          if (outcome.note) screenshotNotes.push(outcome.note);
          if (outcome.summary) summaries.push(outcome.summary);
          modelIssues.push(...outcome.issues);
        }
      }
      if (appFailure) modelIssues.unshift(`The app does not start: ${lastMeaningfulLine(appFailure) || appFailure.split('\n')[0]}`);
    } finally {
      if (app) {
        await env.processes.stop(app.id).catch(() => undefined);
        env.onAppProcess?.(null);
      }
      if (env.browser && web.some((c) => c.kind === 'browser')) {
        await env.browser.closeSession(env.sessionId).catch(() => undefined);
      }
    }
  }

  const judges = checks.filter((c) => c.kind === 'judge');
  let judgeSummary = '';
  if (judges.length) {
    throwIfAborted(env.signal);
    env.onProgress?.('Reviewing the result');
    const deterministic = checks.map((c) => results.get(c.id)).filter((r): r is ReinforceCheckResult => Boolean(r));
    const verdict = await runJudgeChecks(env, judges, deterministic, screenshotNotes);
    for (const check of judges) {
      const s = verdict.scores[check.id] ?? 0;
      results.set(check.id, result(check, s >= PASS_SCORE, s, verdict.summary || 'Scored by the reviewer.'));
    }
    judgeSummary = verdict.summary;
    modelIssues.push(...verdict.issues);
  }

  const ordered = checks.map((c) => results.get(c.id) ?? result(c, null, 0, 'Not run.'));
  const byId = new Map(checks.map((c) => [c.id, c]));
  const failing = ordered
    .filter((r) => r.passed === false && (byId.get(r.checkId)?.kind === 'command' || byId.get(r.checkId)?.kind === 'http'))
    .map((r) => `Check "${r.label}" fails: ${lastMeaningfulLine(r.detail) || 'see the check details'}`);
  return {
    score: {
      total: computeTotal(ordered, checks),
      results: ordered,
      judgeSummary: [judgeSummary, ...summaries].filter((s) => s.trim()).join('\n\n'),
      issues: uniqueIssues([...failing, ...modelIssues], 30),
    },
    screenshots,
  };
}
