import path from 'node:path';
import { pathToFileURL } from 'node:url';
import type { ReinforceRun } from '../../shared/reinforce';
import { resolveHarnessDir } from './live/paths';

/**
 * SPEC-PHASE3.md §21.7 "builder sessions cannot place orders": the environment registered for every builder child
 * session (origin `reinforce`), merged by the tools into each process the session starts. Python picks up
 * `python/localclaude_live/guard/sitecustomize.py` through PYTHONPATH, Node `resources/live-node/guard.mjs` through
 * NODE_OPTIONS=--import; both install the harness order guard (every HTTP method but GET / HEAD / OPTIONS is blocked,
 * the Ollama server excepted). The live champion runner is started by the harness from process.env and never sees it.
 */

export const BUILDER_GUARD_ENV_KEYS = ['LOCALCLAUDE_ACTION_MODE', 'LOCALCLAUDE_ORDER_GUARD', 'PYTHONPATH', 'NODE_OPTIONS', 'LOCALCLAUDE_OLLAMA_URL', 'LOCALCLAUDE_ENV_URL'] as const;

/** Absolute folder of the Python guard bootstrap (holds sitecustomize.py), or null when the harness is not found. */
export function pythonGuardDir(): string | null {
  const harness = resolveHarnessDir('python');
  return harness ? path.join(harness, 'guard') : null;
}

/** Absolute path of the Node guard bootstrap, or null when the harness is not found. */
export function nodeGuardFile(): string | null {
  const harness = resolveHarnessDir('node');
  return harness ? path.join(harness, 'guard.mjs') : null;
}

/**
 * §15.1: the environment's HTTP origin of a run — the first environment spec's readyUrl, else the URL of an http feed;
 * null when the run has neither (mirrors the live engine's envUrl()).
 */
export function runEnvironmentUrl(run: ReinforceRun | null | undefined): string | null {
  for (const spec of run?.config.environment ?? []) {
    if (!spec.readyUrl) continue;
    try {
      return new URL(spec.readyUrl).origin;
    } catch {
      /* not a URL */
    }
  }
  const feed = run?.config.live?.feed;
  if (feed?.kind === 'http') {
    try {
      return new URL(feed.url).origin;
    } catch {
      /* not a URL */
    }
  }
  return null;
}

export interface BuilderGuardEnvInput {
  /** settings.ollamaUrl — the one host the guard exempts (LLM policies decide through it) */
  ollamaUrl: string;
  /** the run's environment URL when known (runEnvironmentUrl) */
  envUrl?: string | null;
}

/** The guard environment of a builder session. */
export function builderGuardEnv(input: BuilderGuardEnvInput): Record<string, string> {
  const env: Record<string, string> = { LOCALCLAUDE_ACTION_MODE: 'shadow', LOCALCLAUDE_ORDER_GUARD: '1' };
  const py = pythonGuardDir();
  if (py) env.PYTHONPATH = py;
  const node = nodeGuardFile();
  if (node) env.NODE_OPTIONS = `--import ${pathToFileURL(node).href}`;
  const ollama = (input.ollamaUrl ?? '').trim();
  if (ollama) env.LOCALCLAUDE_OLLAMA_URL = ollama;
  const envUrl = (input.envUrl ?? '').trim();
  if (envUrl) env.LOCALCLAUDE_ENV_URL = envUrl;
  return env;
}
