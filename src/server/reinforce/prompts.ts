import type {
  GlobalSettings,
  ReinforceCheck,
  ReinforceCheckResult,
  ReinforceConfig,
  ReinforceIteration,
  ReinforceRun,
  ReinforceScore,
  ReinforceSuggestion,
} from '../../shared/protocol';
import type { IterationAudit, ProjectRunPlan, RequirementState, RequirementStatus } from '../../shared/reinforce';
import { truncateMiddle } from '../tools/shell';
import { formatAuditForPrompt } from './audit';

/** Prompts and JSON schemas for the Reinforce model calls (planning, building, judging, reflection, suggest). */

export interface PromptPair {
  system: string;
  user: string;
}

function clip(text: string, max: number): string {
  return truncateMiddle(text ?? '', max, 0.4);
}

function round1(n: number): number {
  return Math.round(n * 10) / 10;
}

export function formatDelta(delta: number | null): string {
  if (delta === null) return '';
  const r = round1(delta);
  return r >= 0 ? `+${r}` : String(r);
}

// ───────────────────────────── schemas ─────────────────────────────

export const PLAN_SCHEMA = {
  type: 'object',
  properties: {
    plan: { type: 'string', description: 'Concrete step-by-step plan for this iteration' },
    focus: { type: 'string', description: 'The most important thing to get right in this iteration' },
    avoid: { type: 'string', description: 'What to avoid (approaches that failed before, risky changes)' },
  },
  required: ['plan', 'focus', 'avoid'],
} as const;

export const BROWSER_JUDGE_SCHEMA = {
  type: 'object',
  properties: {
    score: { type: 'integer', minimum: 0, maximum: 100 },
    summary: { type: 'string' },
    issues: { type: 'array', items: { type: 'string' } },
  },
  required: ['score', 'summary', 'issues'],
} as const;

export const REFLECTION_SCHEMA = {
  type: 'object',
  properties: {
    learnings: { type: 'array', items: { type: 'string' }, maxItems: 5 },
    general: { type: 'array', items: { type: 'boolean' }, maxItems: 5 },
  },
  required: ['learnings', 'general'],
} as const;

export const SUGGEST_SCHEMA = {
  type: 'object',
  properties: {
    checks: {
      type: 'array',
      items: {
        type: 'object',
        properties: {
          kind: { type: 'string', enum: ['command', 'http', 'browser', 'judge'] },
          label: { type: 'string' },
          weight: { type: 'number' },
          command: { type: 'string' },
          url: { type: 'string' },
          expectStatus: { type: 'integer' },
          rubric: { type: 'string' },
        },
        required: ['kind', 'label'],
      },
    },
    appStartCommand: { type: 'string', description: 'Command that starts the app, or "" if none' },
    appUrl: { type: 'string', description: 'URL of the running app, or "" if none' },
    appReadyPattern: { type: 'string', description: 'Text the start command prints when ready, or ""' },
    successCriteria: { type: 'string' },
  },
  required: ['checks', 'appStartCommand', 'appUrl', 'appReadyPattern', 'successCriteria'],
} as const;

/** `{ scores: { <checkId>: 0-100 }, summary, issues[] }` with one required property per judge check. */
export function judgeSchema(checkIds: readonly string[]): Record<string, unknown> {
  const properties: Record<string, unknown> = {};
  for (const id of checkIds) properties[id] = { type: 'integer', minimum: 0, maximum: 100 };
  return {
    type: 'object',
    properties: {
      scores: { type: 'object', properties, required: [...checkIds] },
      summary: { type: 'string' },
      issues: { type: 'array', items: { type: 'string' } },
    },
    required: ['scores', 'summary', 'issues'],
  };
}

// ───────────────────────────── shared formatting ─────────────────────────────

export function describeCheck(check: ReinforceCheck, appUrl: string | null = null): string {
  const url = check.url ? resolveAppUrl(check.url, appUrl) : '';
  switch (check.kind) {
    case 'command':
      return `[command] ${check.label} — runs \`${check.command ?? ''}\`, passes when the exit code is 0`;
    case 'http':
      return `[http] ${check.label} — GET ${url} must return HTTP ${check.expectStatus ?? 200}`;
    case 'browser':
      return `[browser] ${check.label} — opens ${url} in a browser, checks console errors and scores a screenshot: ${check.rubric ?? ''}`;
    default:
      return `[judge] ${check.label} — a reviewer scores 0-100: ${check.rubric ?? ''}`;
  }
}

/** Replaces `{appUrl}` (trailing slashes of the app URL are dropped before joining). */
export function resolveAppUrl(url: string, appUrl: string | null): string {
  if (!url.includes('{appUrl}')) return url;
  const base = (appUrl ?? '').replace(/\/+$/, '');
  return url.replace(/\{appUrl\}/g, base);
}

function resultLine(result: ReinforceCheckResult, check: ReinforceCheck | undefined, detailChars: number): string {
  const status = result.passed === null ? 'not run' : result.passed ? 'PASS' : 'FAIL';
  const kind = check ? `[${check.kind}] ` : '';
  const detail = result.detail.trim() ? `\n    ${clip(result.detail.trim(), detailChars).replace(/\n/g, '\n    ')}` : '';
  return `- ${kind}${result.label}: ${status}, score ${result.score}${detail}`;
}

export function formatScoreBreakdown(score: ReinforceScore | null, checks: readonly ReinforceCheck[], detailChars = 500): string {
  if (!score) return '(not scored yet)';
  const byId = new Map(checks.map((c) => [c.id, c]));
  const lines = [`Total: ${score.total} / 100`];
  for (const r of score.results) lines.push(resultLine(r, byId.get(r.checkId), detailChars));
  if (score.judgeSummary.trim()) lines.push(`Reviewer summary: ${clip(score.judgeSummary.trim(), 1500)}`);
  if (score.issues.length) lines.push(`Issues:\n${score.issues.slice(0, 15).map((i) => `- ${clip(i, 300)}`).join('\n')}`);
  return lines.join('\n');
}

function firstLine(text: string, max = 160): string {
  const line = text.trim().split(/\r?\n/).find((l) => l.trim()) ?? '';
  return line.length > max ? `${line.slice(0, max - 1)}…` : line;
}

export function formatHistory(run: ReinforceRun, maxEntries = 12): string {
  const done = run.iterations.filter((it) => it.phase === 'done');
  if (!done.length) return '(no iterations yet)';
  const shown = done.slice(-maxEntries);
  const lines = shown.map((it) => {
    if (it.index === 0) return `#0 baseline: score ${it.score?.total ?? 'n/a'}`;
    const outcome = it.score ? `score ${it.score.total}${it.delta !== null ? ` (${formatDelta(it.delta)})` : ''}` : 'no score';
    const kept = it.kept === true ? 'kept' : it.kept === false ? 'reverted' : '';
    const err = it.error ? ` — error: ${firstLine(it.error, 120)}` : '';
    return `#${it.index} ${outcome}${kept ? `, ${kept}` : ''}: ${firstLine(it.plan) || '(no plan)'}${err}`;
  });
  if (done.length > shown.length) lines.unshift(`(${done.length - shown.length} earlier iterations omitted)`);
  return lines.join('\n');
}

// ───────────────────────────── §20 requirements, audit, how to run ─────────────────────────────

export const REQUIREMENT_MARKS: Record<RequirementState, string> = { met: '✓', partial: '~', unmet: '✗', unknown: '?' };

function normText(text: string): string {
  return text.trim().toLowerCase().replace(/\s+/g, ' ');
}

/**
 * The run's requirements with their status in `audit` (matched by id and text, else by text — requirements derived
 * again after a goal change never inherit a stale status). No audit → every status is 'unknown'.
 */
export function requirementStatuses(run: ReinforceRun, audit: IterationAudit | null | undefined): RequirementStatus[] {
  const seen = audit?.requirements ?? [];
  return (run.requirements?.items ?? []).map((item) => {
    const text = normText(item.text);
    const match = seen.find((r) => r.id === item.id && normText(r.text) === text) ?? seen.find((r) => normText(r.text) === text);
    return { id: item.id, text: item.text, status: match?.status ?? 'unknown', evidence: match?.evidence ?? null };
  });
}

/** "# Requirements" with ✓ / ~ / ✗ / ? per requirement ('' when the run has none). */
export function formatRequirementsSection(statuses: readonly RequirementStatus[], note = ''): string {
  if (!statuses.length) return '';
  const lines = statuses.map((r) => {
    const evidence = r.evidence && r.status !== 'unknown' ? ` (${clip(r.evidence.replace(/\s+/g, ' ').trim(), 200)})` : '';
    return `- ${REQUIREMENT_MARKS[r.status]} ${clip(r.text.replace(/\s+/g, ' ').trim(), 400)}${evidence}`;
  });
  return [
    '# Requirements',
    `Every one must be met (✓ met · ~ partial · ✗ unmet · ? not checked yet).${note ? ` ${note}` : ''}`,
    ...lines,
  ].join('\n');
}

/** The newest finished iteration after `current` when its audit blocked it — its code is gone, the lesson is not. */
export function blockedAttemptAfter(run: ReinforceRun, current: ReinforceIteration | null): ReinforceIteration | null {
  const from = current?.index ?? -1;
  for (let i = run.iterations.length - 1; i >= 0; i--) {
    const it = run.iterations[i];
    if (it.phase !== 'done') continue;
    if (it.index <= from) return null;
    return it.audit?.blocking ? it : null;
  }
  return null;
}

/** The audit of the version the next iteration starts from, plus the last attempt the audit blocked ('' = none). */
export function auditSections(run: ReinforceRun, current: ReinforceIteration | null, maxChars: number): string {
  const parts: string[] = [];
  if (current?.audit) parts.push(formatAuditForPrompt(current.audit, `Audit of iteration #${current.index} — fix these first`, maxChars));
  const blocked = blockedAttemptAfter(run, current);
  if (blocked?.audit) {
    const what = blocked.kept === false ? 'was reverted because of these proven problems — do not repeat them' : 'was not kept because of these proven problems — do not repeat them';
    parts.push(formatAuditForPrompt(blocked.audit, `Iteration #${blocked.index} ${what}`, Math.min(2000, maxChars)));
  }
  return parts.filter(Boolean).join('\n\n');
}

/** "# How to run this project" from the detected run plan ('' when there is none). */
export function runPlanSection(plan: ProjectRunPlan | null | undefined): string {
  if (!plan) return '';
  const commands = (
    [
      ['Install', plan.install],
      ['Build', plan.build],
      ['Test', plan.test],
      ['Run', plan.run],
    ] as const
  )
    .filter(([, cmd]) => cmd && cmd.trim())
    .map(([label, cmd]) => `- ${label}: \`${cmd!.trim()}\``);
  if (plan.url?.trim()) commands.push(`- ${plan.kind === 'static' ? 'Open' : 'URL'}: ${plan.url.trim()}`);
  const summary = plan.summary.trim();
  if (!summary && !commands.length) return '';
  return ['# How to run this project', summary ? clip(summary, 600) : '', ...commands].filter(Boolean).join('\n');
}

/** Plain rules for every GOAL builder: build it, run it yourself, never game the checks (§20). */
export const BUILDING_AND_RUNNING = [
  '# Building and running',
  '- If the project folder is new or empty: create one clear entry point (for example main.py, index.js or index.html) and a README.md with the exact commands to install, run and test the project.',
  "- Write real tests that import and call the project's own code (not a copy of it). Put them where the test command finds them.",
  '- RUN what you built yourself: start the program, run the tests, open the app. Read the output before you claim that anything works.',
  '- Never delete, skip or weaken tests or check scripts to make them pass (no skip markers, no fewer assertions, no "exit 0", "|| true" or "echo ok"). Fix the code instead.',
  '- No TODO, placeholder, stub or fake data in the code you hand in.',
  '- The engine audits every change: the syntax of the changed files, placeholder code, removed / skipped / weakened tests and check scripts, the claims in your report against the real check results, and a reviewer that must quote the code. Every proven problem costs score and can revert the whole iteration.',
].join('\n');

export function composePlanText(plan: string, focus: string, avoid: string): string {
  const parts = [plan.trim()];
  if (focus.trim()) parts.push(`Focus: ${focus.trim()}`);
  if (avoid.trim()) parts.push(`Avoid: ${avoid.trim()}`);
  return parts.filter(Boolean).join('\n\n');
}

// ───────────────────────────── planning ─────────────────────────────

export interface PlanningPromptInput {
  run: ReinforceRun;
  iterationIndex: number;
  /** The iteration whose code is currently checked out (what the builder starts from) */
  current: ReinforceIteration | null;
  /** Lessons from the run and the project memory */
  lessons: readonly string[];
  differentApproach: boolean;
  /** What the user asked for in the run's chat since the last iteration (SPEC-PHASE3 §10.1) */
  instructions?: readonly string[];
}

function instructionList(instructions: readonly string[] | undefined): string {
  return (instructions ?? [])
    .map((t) => t.trim())
    .filter(Boolean)
    .map((t) => `- ${clip(t, 2000).replace(/\n/g, '\n  ')}`)
    .join('\n');
}

export function buildPlanningPrompt(input: PlanningPromptInput): PromptPair {
  const { run } = input;
  const cfg = run.config;
  const system = [
    'You are the planner of an autonomous build-test-improve loop. A coding agent will implement your plan in the project folder; automated checks then score the result from 0 to 100.',
    'Write a concrete, achievable plan for ONE iteration that raises the score the most: fix the problems the audit proved first, then failing checks, then unmet (✗) and partial (~) requirements, then the listed issues, then polish. Name files, commands and behaviours precisely. Do not repeat approaches that did not improve the score.',
    'Never plan to delete, skip or weaken tests or check scripts — the engine audits every change and reverts such iterations.',
    'Reply with JSON only: {"plan": "...", "focus": "...", "avoid": "..."}.',
  ].join('\n');
  const asked = instructionList(input.instructions);
  const requirements = requirementStatuses(run, input.current?.audit);
  const unmet = requirements.filter((r) => r.status === 'unmet' || r.status === 'partial');
  const user = [
    `# Goal\n${clip(cfg.goal, 6000)}`,
    `# Success criteria\n${cfg.successCriteria.trim() ? clip(cfg.successCriteria, 3000) : '(none given — use the goal)'}`,
    formatRequirementsSection(requirements, unmet.length ? `Not done yet: ${unmet.length} — plan the work for them.` : ''),
    asked ? `# The user asked (highest priority — make these part of this iteration's plan)\n${asked}` : '',
    `# Checks\n${cfg.checks.map((c) => `- ${describeCheck(c, cfg.appUrl)}`).join('\n') || '(none)'}`,
    `# Current version (iteration #${input.current?.index ?? 0}) — the next iteration starts from this code\n${formatScoreBreakdown(input.current?.score ?? null, cfg.checks, 500)}`,
    auditSections(run, input.current, 3000),
    `# History\n${formatHistory(run)}`,
    `# Lessons learned\n${input.lessons.length ? input.lessons.slice(-25).map((l) => `- ${l}`).join('\n') : '(none yet)'}`,
    `# Target\nScore ${cfg.targetScore} or more with every command check passing${requirements.length ? ' and every requirement met' : ''}. This is iteration #${input.iterationIndex} of at most ${cfg.maxIterations}; the builder gets about ${cfg.stepsPerIteration} tool steps.`,
    input.differentApproach
      ? '# Important\nThe last iterations did not improve the score. Choose a clearly DIFFERENT approach from the ones in the history (another technique, structure or library), and say in "avoid" what to stop doing.'
      : '',
  ]
    .filter(Boolean)
    .join('\n\n');
  return { system, user };
}

// ───────────────────────────── building ─────────────────────────────

/**
 * SPEC-PHASE3.md §14.2: the managed environment processes are restarted for the builder automatically (build step
 * declared in .localclaude/environment.json, tunables in params.json). Empty string without an environment.
 */
export function managedEnvironmentSection(cfg: Pick<ReinforceConfig, 'environment'>): string {
  const specs = cfg.environment ?? [];
  if (!specs.length) return '';
  const lines = specs.map((s) => {
    const where = s.cwd ? ` (in \`${s.cwd}\`)` : '';
    const ready = s.readyUrl ? ` — answers at ${s.readyUrl}` : '';
    const build = s.buildCommand ? ` — build step \`${s.buildCommand}\`` : '';
    return `- ${s.name || s.id} (id \`${s.id}\`): \`${s.command}\`${where}${ready}${build}${s.hotReload ? ' — reloads code by itself' : ''}`;
  });
  return [
    '# Managed environment (already running — engine-managed)',
    'The engine started these programs for this iteration and keeps them running:',
    ...lines,
    'Do NOT start, stop or restart them yourself (no start_process / run_command with these commands, never kill processes). After your session the engine restarts every process whose code changed (running its build step first), so your changes are live for the evaluation.',
    `- If a process needs a build step before it picks up code changes, declare it in \`.localclaude/environment.json\`: ${'`{ "<processId>": { "buildCommand": "npm run build", "hotReload": false } }`'} (\`hotReload: true\` = it reloads changed code itself and must never be restarted). If the code is not built for that, keeping a JSON the process reads is enough.`,
    '- Put tunable parameters (thresholds, sizes, intervals) into a `params.json` next to the code and read it at startup, so tuning never needs a rebuild.',
  ].join('\n');
}

export interface BuilderPromptInput {
  run: ReinforceRun;
  iteration: ReinforceIteration;
  current: ReinforceIteration | null;
  settings: Pick<GlobalSettings, 'enableBrowserTools' | 'enableVisionTools'>;
  differentApproach: boolean;
  /** What the user asked for in the run's chat (taken for this iteration) */
  instructions?: readonly string[];
}

export function buildBuilderPrompt(input: BuilderPromptInput): string {
  const { run, iteration, settings } = input;
  const cfg = run.config;
  const score = input.current?.score ?? null;
  const byId = new Map((score?.results ?? []).map((r) => [r.checkId, r]));
  const checkLines = cfg.checks.map((c) => {
    const r = byId.get(c.id);
    const state = !r ? 'not scored yet' : r.passed === null ? 'not run yet' : r.passed ? `passing (score ${r.score})` : `FAILING (score ${r.score})`;
    const detail = r && r.passed !== true && r.detail.trim() ? `\n  Last result: ${clip(r.detail.trim(), 900).replace(/\n/g, '\n  ')}` : '';
    return `- ${describeCheck(c, cfg.appUrl)} — ${state}${detail}`;
  });
  const issues = score?.issues.length ? score.issues.slice(0, 12).map((i) => `- ${clip(i, 300)}`).join('\n') : '';

  const hasWebChecks = cfg.checks.some((c) => c.kind === 'http' || c.kind === 'browser') || Boolean(cfg.appUrl);
  const steps: string[] = [
    'Work autonomously: nobody will answer questions, so make sensible decisions yourself. Keep going until the plan is implemented and verified.',
    'Implement the plan. Read the relevant files before editing them.',
    'Run the command checks yourself with run_command (for example the test or build commands above) and fix every failure you see. Re-run until they pass.',
  ];
  if (hasWebChecks) {
    const start = cfg.appStartCommand
      ? `start the app with start_process (command \`${cfg.appStartCommand}\`${cfg.appReadyPattern ? `, wait_for "${cfg.appReadyPattern}"` : ''})`
      : 'start the app with start_process';
    steps.push(
      settings.enableBrowserTools
        ? `Test it live: ${start}, open ${cfg.appUrl ?? 'the app URL'} with the browser tool, read the browser console for errors${
            settings.enableVisionTools ? ', take a screenshot to see what it looks like' : ''
          }, and click through the main flows. Fix every error or visual problem you find, then reload and check again.`
        : `Test it live: ${start} and request ${cfg.appUrl ?? 'the app URL'} with http_request. Fix every error you find.`,
    );
  }
  steps.push(
    'Stop every process you started (stop_process) before you finish.',
    'Do not run git commands that commit, reset, stash or switch branches — checkpoints are handled for you.',
    'Finish with a short report: what you changed (files), how you verified it: the exact commands you ran and what they printed, and what still fails.',
  );

  return [
    `You are working on iteration #${iteration.index} of an autonomous improvement loop (Somnus AI DevTool Reinforce) in this project.`,
    `# Goal\n${clip(cfg.goal, 8000)}`,
    managedEnvironmentSection(cfg),
    `# Success criteria\n${cfg.successCriteria.trim() ? clip(cfg.successCriteria, 4000) : '(none given — the goal is the criterion)'}`,
    formatRequirementsSection(requirementStatuses(run, input.current?.audit)),
    `# Plan for this iteration\n${clip(iteration.plan || 'Fix the failing checks and the known issues.', 6000)}`,
    instructionList(input.instructions)
      ? `# The user asked\n${instructionList(input.instructions)}\nDo what the user asked as part of this iteration, even where the plan does not mention it.`
      : '',
    input.differentApproach ? '# Note\nRecent iterations did not improve the score — take a different approach than before.' : '',
    auditSections(run, input.current, 3000),
    `# Current score\n${score ? `${score.total} / 100` : 'not scored yet'} (target ${cfg.targetScore})`,
    `# Checks that will score your work\n${checkLines.join('\n') || '(no checks)'}`,
    issues ? `# Known issues\n${issues}` : '',
    cfg.appStartCommand || cfg.appUrl
      ? `# App\n${cfg.appStartCommand ? `Start command: \`${cfg.appStartCommand}\`${cfg.appReadyPattern ? ` (ready when the output contains "${cfg.appReadyPattern}")` : ''}\n` : ''}${cfg.appUrl ? `URL: ${cfg.appUrl}` : ''}`.trim()
      : '',
    runPlanSection(run.runPlan),
    BUILDING_AND_RUNNING,
    `# Instructions\n${steps.map((s, i) => `${i + 1}. ${s}`).join('\n')}`,
  ]
    .filter(Boolean)
    .join('\n\n');
}

// ───────────────────────────── judging ─────────────────────────────

export interface JudgePromptInput {
  config: ReinforceConfig;
  checks: readonly ReinforceCheck[];
  diffStat: string;
  fileTree: string;
  excerpts: string;
  results: readonly ReinforceCheckResult[];
  screenshotNotes: readonly string[];
}

export function buildJudgePrompt(input: JudgePromptInput): PromptPair {
  const cfg = input.config;
  const system = [
    'You are a strict, fair reviewer scoring the current state of a software project against its goal.',
    'Score each check from 0 (not done / broken) to 100 (perfect). Base scores only on the evidence given: changes, files, automated check results and screenshot descriptions. Do not reward plans or claims that are not visible in the evidence.',
    'List concrete issues that keep the scores down, most important first.',
    `Reply with JSON only: {"scores": {${input.checks.map((c) => `"${c.id}": 0-100`).join(', ')}}, "summary": "...", "issues": ["..."]}.`,
  ].join('\n');
  const user = [
    `# Goal\n${clip(cfg.goal, 6000)}`,
    `# Success criteria\n${cfg.successCriteria.trim() ? clip(cfg.successCriteria, 3000) : '(none given — use the goal)'}`,
    `# Checks to score\n${input.checks.map((c) => `- "${c.id}" (${c.label}): ${c.rubric ?? ''}`).join('\n')}`,
    `# Automated check results\n${input.results.length ? input.results.map((r) => resultLine(r, undefined, 400)).join('\n') : '(none)'}`,
    input.screenshotNotes.length ? `# What the app looks like\n${input.screenshotNotes.map((n) => clip(n, 3000)).join('\n\n')}` : '',
    `# Changes since the start of the run (git diff --stat)\n${clip(input.diffStat, 4000)}`,
    `# Files (depth 3)\n${clip(input.fileTree, 6000)}`,
    `# Key file excerpts\n${input.excerpts || '(none)'}`,
  ]
    .filter(Boolean)
    .join('\n\n');
  return { system, user };
}

export interface BrowserJudgePromptInput {
  config: ReinforceConfig;
  check: ReinforceCheck;
  requestedUrl: string;
  finalUrl: string;
  title: string;
  status: number | null;
  consoleErrors: readonly string[];
  snapshot: string;
  description: string | null;
  hasImage: boolean;
}

export function buildBrowserJudgePrompt(input: BrowserJudgePromptInput): PromptPair {
  const system = [
    'You are a strict QA reviewer. You judge a web page that was opened in a real browser by an automated evaluator.',
    'Score the page from 0 to 100 against the rubric and the goal. Console errors, blank or broken pages and missing features must lower the score a lot.',
    'Reply with JSON only: {"score": 0-100, "summary": "...", "issues": ["..."]}.',
  ].join('\n');
  const errors = input.consoleErrors.length
    ? input.consoleErrors.slice(0, 20).map((e) => `- ${clip(e, 400)}`).join('\n')
    : '(none)';
  const user = [
    `# Goal\n${clip(input.config.goal, 4000)}`,
    `# Rubric\n${input.check.rubric ?? ''}`,
    `# Page\nRequested: ${input.requestedUrl}\nFinal URL: ${input.finalUrl}\nTitle: ${input.title || '(none)'}\nHTTP status: ${input.status ?? 'n/a'}`,
    `# Console errors\n${errors}`,
    input.hasImage
      ? '# Screenshot\nThe screenshot of the page is attached.'
      : `# Screenshot\n${input.description ? clip(input.description, 5000) : '(no screenshot description available)'}`,
    `# Page structure (accessibility snapshot)\n${input.snapshot ? clip(input.snapshot, 4000) : '(not available)'}`,
  ].join('\n\n');
  return { system, user };
}

// ───────────────────────────── reflection ─────────────────────────────

export interface ReflectionPromptInput {
  run: ReinforceRun;
  iteration: ReinforceIteration;
  bestBefore: number | null;
  improved: boolean;
  reverted: boolean;
  lessons: readonly string[];
}

export function buildReflectionPrompt(input: ReflectionPromptInput): PromptPair {
  const { run, iteration } = input;
  const audit = iteration.audit ?? null;
  const outcome = audit?.blocking
    ? `The engine's audit proved problems in the work (see the audit below), so it was not kept as the new best version${input.reverted ? ' and the changes were reverted to the best version' : ''}.`
    : input.improved
      ? 'The score improved and the result was kept as the new best version.'
      : input.reverted
        ? 'The score got worse and the changes were reverted to the best version.'
        : 'The score did not improve.';
  const auditTitle = audit
    ? `Audit of iteration #${iteration.index} (${audit.penalty > 0 ? `−${audit.penalty} points` : 'no penalty'}${audit.blocking ? ', blocked' : ''})`
    : '';
  const system = [
    'You extract lessons from one iteration of an autonomous coding loop so that future runs work better.',
    'Write at most 5 short, concrete, reusable lessons (one sentence each), e.g. "Run `npm run build` before testing in the browser — the dev server serves stale assets." Skip anything obvious, vague or specific to this single attempt.',
    'For each lesson set general=true only if it is useful for other projects too (not tied to this code base).',
    'Reply with JSON only: {"learnings": ["..."], "general": [true, false]}.',
  ].join('\n');
  const user = [
    `# Goal\n${clip(run.config.goal, 3000)}`,
    `# Iteration #${iteration.index} plan\n${clip(iteration.plan, 3000)}`,
    `# Builder report\n${iteration.builderReport.trim() ? clip(iteration.builderReport, 4000) : '(no report)'}`,
    `# Result\n${outcome} Best score before: ${input.bestBefore ?? 'n/a'}.\n${formatScoreBreakdown(iteration.score, run.config.checks, 300)}`,
    audit ? formatAuditForPrompt(audit, auditTitle, 2500) : '',
    iteration.error ? `# Error\n${clip(iteration.error, 1000)}` : '',
    `# Lessons already known (do not repeat)\n${input.lessons.length ? input.lessons.slice(-30).map((l) => `- ${l}`).join('\n') : '(none)'}`,
  ]
    .filter(Boolean)
    .join('\n\n');
  return { system, user };
}

// ───────────────────────────── suggest ─────────────────────────────

export function buildSuggestPrompt(input: { goal: string; workspace: string; inspection: string; heuristic: ReinforceSuggestion }): PromptPair {
  const system = [
    'You set up automated checks for an autonomous build-test-improve loop. The checks score the project after every iteration.',
    'Check kinds: "command" (a shell command that must exit 0, e.g. "npm test"; Windows PowerShell), "http" (GET a URL of the running app, expects a status), "browser" (open a URL in a browser and score a screenshot with a rubric), "judge" (a reviewer scores the code/result 0-100 with a rubric).',
    'Use only commands that exist in this project (see package.json scripts etc.). If the project is empty, suggest the checks that will make sense once it is built for the goal. URLs of the running app should use "{appUrl}", e.g. "{appUrl}/".',
    'Always include at least one judge check about the goal. Keep it to 2-6 checks with weights (1 = normal, 2 = important).',
    'Reply with JSON only.',
  ].join('\n');
  const user = [
    `# Goal\n${clip(input.goal, 6000)}`,
    `# Project folder\n${input.workspace}`,
    `# What is in the folder\n${clip(input.inspection, 12000)}`,
    `# Detected defaults (improve on them)\n${JSON.stringify(input.heuristic, null, 2)}`,
  ].join('\n\n');
  return { system, user };
}
