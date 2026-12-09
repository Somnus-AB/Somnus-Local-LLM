import fsp from 'node:fs/promises';
import path from 'node:path';
import { pathToFileURL } from 'node:url';
import type { GlobalSettings, ReinforceCheck, ReinforceSuggestion } from '../../shared/protocol';
import type { OllamaClient } from '../ollama/types';
import { truncateMiddle } from '../tools/shell';
import { renderFileTree } from './git';
import { asObject, asText, callModelJson, isAbortLike } from './llm';
import { planFromInspection, readRunSources, runSourceCandidates } from './project';
import { SUGGEST_SCHEMA, buildSuggestPrompt } from './prompts';
import { normalizeChecks, normalizeChecksLenient } from './validate';

/**
 * `POST /api/reinforce/suggest` (SPEC-PHASE3.md §4.2): inspects package.json scripts / pyproject / Makefile / test
 * folders / index.html, derives sensible default checks and app settings, and lets a model improve them (validated
 * JSON). Without a model — or when the model's answer is unusable — the heuristic suggestion is returned.
 */

const SKIP_DIRS = new Set([
  'node_modules',
  '.git',
  'dist',
  'build',
  'out',
  '.next',
  '.nuxt',
  '.svelte-kit',
  'coverage',
  '.venv',
  'venv',
  'env',
  '__pycache__',
  '.localclaude',
  'target',
  '.idea',
  '.vscode',
  '.turbo',
  '.cache',
  'vendor',
]);
const MAX_LISTED_FILES = 400;
const MAX_READ_BYTES = 256 * 1024;
const NPM_DEFAULT_TEST = /no test specified/i;

export interface WorkspaceInspection {
  workspace: string;
  /** workspace-relative, forward slashes, depth ≤ 3 */
  files: string[];
  truncated: boolean;
  packageJson: { raw: string; scripts: Record<string, string>; dependencies: string[] } | null;
  packageManager: 'npm' | 'pnpm' | 'yarn' | 'bun';
  pyproject: string | null;
  requirements: string | null;
  makefile: string | null;
  readme: string | null;
  /** workspace-relative path of the main index.html (static sites) */
  indexHtml: string | null;
  /** §20: entry files read for run detection (workspace-relative path as listed → first 64 KB), see project.ts */
  sources?: Record<string, string>;
}

async function readSmall(file: string): Promise<string | null> {
  try {
    const stat = await fsp.stat(file);
    if (!stat.isFile() || stat.size > MAX_READ_BYTES) return null;
    return (await fsp.readFile(file, 'utf8')).replace(/^﻿/, '');
  } catch {
    return null;
  }
}

async function listWorkspaceFiles(root: string, maxDepth = 3): Promise<{ files: string[]; truncated: boolean }> {
  const files: string[] = [];
  let truncated = false;
  const queue: { dir: string; rel: string; depth: number }[] = [{ dir: root, rel: '', depth: 0 }];
  while (queue.length) {
    const { dir, rel, depth } = queue.shift()!;
    let entries: import('node:fs').Dirent[];
    try {
      entries = await fsp.readdir(dir, { withFileTypes: true });
    } catch {
      continue;
    }
    entries.sort((a, b) => a.name.localeCompare(b.name));
    for (const e of entries) {
      const childRel = rel ? `${rel}/${e.name}` : e.name;
      if (e.isDirectory()) {
        if (SKIP_DIRS.has(e.name.toLowerCase())) continue;
        if (depth + 1 < maxDepth) queue.push({ dir: path.join(dir, e.name), rel: childRel, depth: depth + 1 });
        continue;
      }
      if (!e.isFile()) continue;
      if (files.length >= MAX_LISTED_FILES) {
        truncated = true;
        return { files, truncated };
      }
      files.push(childRel);
    }
  }
  return { files, truncated };
}

/** Collects what the heuristic and the model need to know about a project folder. */
export async function inspectWorkspace(workspace: string): Promise<WorkspaceInspection> {
  const root = path.resolve(workspace);
  const { files, truncated } = await listWorkspaceFiles(root);
  const has = (name: string) => files.some((f) => f.toLowerCase() === name.toLowerCase());
  const rawPackage = has('package.json') ? await readSmall(path.join(root, 'package.json')) : null;
  let packageJson: WorkspaceInspection['packageJson'] = null;
  if (rawPackage) {
    try {
      const parsed = JSON.parse(rawPackage) as Record<string, unknown>;
      const scripts: Record<string, string> = {};
      if (parsed.scripts && typeof parsed.scripts === 'object') {
        for (const [k, v] of Object.entries(parsed.scripts as Record<string, unknown>)) if (typeof v === 'string') scripts[k] = v;
      }
      const dependencies = ['dependencies', 'devDependencies', 'peerDependencies'].flatMap((key) =>
        parsed[key] && typeof parsed[key] === 'object' ? Object.keys(parsed[key] as Record<string, unknown>) : [],
      );
      packageJson = { raw: rawPackage, scripts, dependencies: [...new Set(dependencies)] };
    } catch {
      packageJson = { raw: rawPackage, scripts: {}, dependencies: [] };
    }
  }
  const packageManager: WorkspaceInspection['packageManager'] = has('pnpm-lock.yaml')
    ? 'pnpm'
    : has('yarn.lock')
      ? 'yarn'
      : has('bun.lockb') || has('bun.lock')
        ? 'bun'
        : 'npm';
  const readmeName = files.find((f) => /^readme(\.md|\.txt)?$/i.test(f));
  const makefileName = files.find((f) => /^(makefile|gnumakefile)$/i.test(f));
  const indexHtml =
    ['index.html', 'public/index.html', 'src/index.html', 'www/index.html'].map((c) => files.find((f) => f.toLowerCase() === c)).find(Boolean) ??
    null;
  return {
    workspace: root,
    files,
    truncated,
    packageJson,
    packageManager,
    pyproject: has('pyproject.toml') ? await readSmall(path.join(root, 'pyproject.toml')) : null,
    requirements: has('requirements.txt') ? await readSmall(path.join(root, 'requirements.txt')) : null,
    makefile: makefileName ? await readSmall(path.join(root, makefileName)) : null,
    readme: readmeName ? await readSmall(path.join(root, readmeName)) : null,
    indexHtml,
    sources: await readRunSources(root, runSourceCandidates(files, packageJson)),
  };
}

/** `npm test` / `npm start` / `npm run dev`, `pnpm …`, `yarn dev`, `bun run …` for a package script. */
export function scriptCommand(pm: WorkspaceInspection['packageManager'], script: string): string {
  if (pm === 'npm') return script === 'test' || script === 'start' ? `npm ${script}` : `npm run ${script}`;
  if (pm === 'yarn') return `yarn ${script}`;
  if (pm === 'pnpm') return script === 'test' || script === 'start' ? `pnpm ${script}` : `pnpm run ${script}`;
  return `bun run ${script}`;
}

function shortGoal(goal: string, max = 300): string {
  const t = goal.replace(/\s+/g, ' ').trim();
  return t.length > max ? `${t.slice(0, max - 1)}…` : t;
}

type RawCheck = Omit<ReinforceCheck, 'id'>;

/** A package.json dev / start script of a known web framework (port table + explicit --port / PORT=). */
export function detectApp(ins: WorkspaceInspection): { command: string; url: string; readyPattern: string | null } | null {
  const pkg = ins.packageJson;
  if (!pkg) return null;
  const script = pkg.scripts.dev ? 'dev' : pkg.scripts.start ? 'start' : null;
  if (!script) return null;
  const text = pkg.scripts[script];
  const deps = new Set(pkg.dependencies);
  const explicitPort = /(?:--port[= ]|\s-p\s+|PORT=)(\d{2,5})\b/.exec(text)?.[1] ?? null;
  let port: string | null = null;
  let readyPattern: string | null = null;
  if (deps.has('next') || /\bnext\b/.test(text)) {
    port = '3000';
    readyPattern = '/ready|started server|Local:/i';
  } else if (deps.has('astro') || /\bastro\b/.test(text)) {
    port = '4321';
    readyPattern = '/Local|ready/i';
  } else if (deps.has('@angular/core') || /\bng serve\b/.test(text)) {
    port = '4200';
    readyPattern = '/Local:|compiled/i';
  } else if (deps.has('react-scripts')) {
    port = '3000';
    readyPattern = '/compiled|Local:/i';
  } else if (deps.has('vite') || /\bvite\b/.test(text)) {
    port = '5173';
    readyPattern = 'Local:';
  }
  port = explicitPort ?? port;
  if (!port) return null;
  return { command: scriptCommand(ins.packageManager, script), url: `http://localhost:${port}`, readyPattern };
}

/** Default checks and app settings derived from the project files. */
export function heuristicSuggestion(ins: WorkspaceInspection, goal: string): ReinforceSuggestion {
  const checks: RawCheck[] = [];
  const pkg = ins.packageJson;
  const pm = ins.packageManager;
  if (pkg) {
    const s = pkg.scripts;
    if (s.test && !NPM_DEFAULT_TEST.test(s.test)) checks.push({ kind: 'command', label: 'Tests pass', command: scriptCommand(pm, 'test'), weight: 2 });
    if (s.typecheck) checks.push({ kind: 'command', label: 'Type check passes', command: scriptCommand(pm, 'typecheck'), weight: 1 });
    if (s.build) checks.push({ kind: 'command', label: 'Build succeeds', command: scriptCommand(pm, 'build'), weight: 1 });
  }
  const hasPythonTests =
    ins.files.some((f) => /(^|\/)(test_[^/]+|[^/]+_test)\.py$/i.test(f)) || /pytest/i.test(`${ins.pyproject ?? ''}\n${ins.requirements ?? ''}`);
  if (hasPythonTests) checks.push({ kind: 'command', label: 'Python tests pass', command: 'python -m pytest -q', weight: 2 });
  if (ins.files.includes('Cargo.toml')) checks.push({ kind: 'command', label: 'Cargo tests pass', command: 'cargo test', weight: 2 });
  if (ins.files.includes('go.mod')) checks.push({ kind: 'command', label: 'Go tests pass', command: 'go test ./...', weight: 2 });
  if (ins.makefile && /^test\s*:/m.test(ins.makefile) && !checks.some((c) => c.kind === 'command')) {
    checks.push({ kind: 'command', label: 'Tests pass', command: 'make test', weight: 2 });
  }

  // §20: the run detection (framework dev servers, plain Node / Python web apps, Go / Rust servers, README commands)
  const plan = planFromInspection(ins);
  const app = detectApp(ins) ?? (plan.kind === 'server' && plan.run && plan.url ? { command: plan.run, url: plan.url, readyPattern: plan.readyPattern } : null);
  if (app) {
    checks.push({ kind: 'http', label: 'App responds', url: '{appUrl}/', expectStatus: 200, weight: 1 });
    checks.push({
      kind: 'browser',
      label: 'Works in the browser',
      url: '{appUrl}/',
      rubric: `The app loads without console errors, looks polished and does what the goal describes: ${shortGoal(goal) || 'the goal of the run'}`,
      weight: 2,
    });
  } else if (ins.indexHtml && !pkg) {
    checks.push({
      kind: 'browser',
      label: 'Page works in the browser',
      url: pathToFileURL(path.join(ins.workspace, ins.indexHtml)).href,
      rubric: `The page loads without console errors, looks polished and does what the goal describes: ${shortGoal(goal) || 'the goal of the run'}`,
      weight: 2,
    });
  }
  checks.push({
    kind: 'judge',
    label: 'Meets the goal',
    rubric: `How completely and how well the project achieves the goal${goal.trim() ? `: ${shortGoal(goal)}` : '.'}`,
    weight: 2,
  });
  return {
    checks: normalizeChecks(checks),
    appStartCommand: app?.command ?? null,
    appUrl: app?.url ?? null,
    appReadyPattern: app?.readyPattern ?? null,
    successCriteria: 'Every check passes, there are no errors, and the result fully does what the goal describes.',
  };
}

/** Human-readable inspection for the suggest prompt. */
export function describeInspection(ins: WorkspaceInspection): string {
  if (!ins.files.length) return '(the folder is empty)';
  const parts = [`Files (depth 3${ins.truncated ? ', list truncated' : ''}):\n${renderFileTree(ins.files, 3, 150)}`];
  if (ins.packageJson) parts.push(`package.json:\n${truncateMiddle(ins.packageJson.raw, 3000, 0.8)}`);
  if (ins.pyproject) parts.push(`pyproject.toml:\n${truncateMiddle(ins.pyproject, 2000, 0.8)}`);
  if (ins.requirements) parts.push(`requirements.txt:\n${truncateMiddle(ins.requirements, 1000, 0.8)}`);
  if (ins.makefile) parts.push(`Makefile:\n${truncateMiddle(ins.makefile, 1500, 0.8)}`);
  if (ins.readme) parts.push(`README:\n${truncateMiddle(ins.readme, 1500, 0.8)}`);
  return parts.join('\n\n');
}

function validRegexPattern(pattern: string): boolean {
  const m = /^\/([\s\S]+)\/([a-z]*)$/.exec(pattern);
  if (!m) return true;
  try {
    new RegExp(m[1], m[2].replace(/[gy]/g, ''));
    return true;
  } catch {
    return false;
  }
}

/** Validates a model's suggestion; invalid checks are dropped, a judge check about the goal is always present. */
export function parseSuggestion(value: unknown, heuristic: ReinforceSuggestion): ReinforceSuggestion {
  const o = asObject(value);
  const rawChecks = Array.isArray(o.checks)
    ? o.checks.map((c) => {
        if (!c || typeof c !== 'object' || Array.isArray(c)) return c;
        const copy: Record<string, unknown> = {};
        for (const [k, v] of Object.entries(c as Record<string, unknown>)) {
          if (v === '' || v === null || (k === 'expectStatus' && !v)) continue;
          copy[k] = v;
        }
        delete copy.id;
        return copy;
      })
    : [];
  let checks = normalizeChecksLenient(rawChecks);
  if (!checks.length) throw new Error('"checks" must contain at least one valid check');

  const urlText = asText(o.appUrl, 2000);
  let appUrl: string | null = null;
  if (urlText) {
    try {
      const u = new URL(urlText);
      if (u.protocol === 'http:' || u.protocol === 'https:') appUrl = urlText;
    } catch {
      appUrl = null;
    }
  }
  if (!appUrl && checks.some((c) => c.url?.includes('{appUrl}'))) appUrl = heuristic.appUrl;
  if (!appUrl) checks = checks.filter((c) => !c.url?.includes('{appUrl}'));
  if (!checks.some((c) => c.kind === 'judge')) {
    const judge = heuristic.checks.find((c) => c.kind === 'judge');
    if (judge) checks = normalizeChecks([...checks, { ...judge, id: undefined }]);
  }
  if (!checks.length) throw new Error('"checks" must contain at least one usable check');
  const pattern = asText(o.appReadyPattern, 500);
  return {
    checks,
    appStartCommand: asText(o.appStartCommand, 4000) || (appUrl && appUrl === heuristic.appUrl ? heuristic.appStartCommand : null),
    appUrl,
    appReadyPattern: pattern && validRegexPattern(pattern) ? pattern : appUrl && appUrl === heuristic.appUrl ? heuristic.appReadyPattern : null,
    successCriteria: asText(o.successCriteria, 4000) || heuristic.successCriteria,
  };
}

export interface SuggestOptions {
  workspace: string;
  goal: string;
  ollama: OllamaClient | null;
  /** Model that improves the heuristic suggestion; null → heuristic only */
  model: string | null;
  settings: Pick<GlobalSettings, 'keepAlive'>;
  signal?: AbortSignal;
}

export async function suggestChecks(opts: SuggestOptions): Promise<ReinforceSuggestion> {
  const inspection = await inspectWorkspace(opts.workspace);
  const heuristic = heuristicSuggestion(inspection, opts.goal);
  const model = opts.model?.trim();
  if (!opts.ollama || !model) return heuristic;
  const prompt = buildSuggestPrompt({
    goal: opts.goal,
    workspace: inspection.workspace,
    inspection: describeInspection(inspection),
    heuristic,
  });
  try {
    return await callModelJson({
      ollama: opts.ollama,
      model,
      system: prompt.system,
      user: prompt.user,
      schema: SUGGEST_SCHEMA as unknown as Record<string, unknown>,
      keepAlive: opts.settings.keepAlive,
      numCtx: 16384,
      signal: opts.signal,
      validate: (value) => parseSuggestion(value, heuristic),
    });
  } catch (err) {
    if (isAbortLike(err) && opts.signal?.aborted) throw err;
    console.warn(`[localclaude] reinforce suggest: using the detected defaults (${(err as Error).message}).`);
    return heuristic;
  }
}
