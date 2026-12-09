import path from 'node:path';

/**
 * Per-session environment for the processes the tools start (SPEC-PHASE3.md §21.7 "builder sessions cannot place
 * orders"): the Reinforce engines register guard variables (LOCALCLAUDE_ACTION_MODE=shadow, PYTHONPATH / NODE_OPTIONS
 * pointing at the order-guard bootstraps, …) for every builder child session, and run_command, start_process and the
 * terminal tool merge them into the environment of everything they spawn for that session. Harness processes are not
 * affected: they build their environment from process.env themselves (live/paths.ts harnessEnv).
 */

const registry = new Map<string, Record<string, string>>();

/** Variables whose registered value is joined with an existing one instead of replacing it. */
const PATH_LIKE: Record<string, { separator: string; position: 'prepend' | 'append' }> = {
  PYTHONPATH: { separator: path.delimiter, position: 'prepend' },
  NODE_OPTIONS: { separator: ' ', position: 'append' },
};

/** Registers (or, with null / an empty object, forgets) the extra environment of a session's tool processes. */
export function setSessionEnv(sessionId: string, env: Record<string, string> | null): void {
  const clean: Record<string, string> = {};
  for (const [key, value] of Object.entries(env ?? {})) {
    if (typeof key === 'string' && key.trim() && typeof value === 'string') clean[key] = value;
  }
  if (Object.keys(clean).length === 0) registry.delete(sessionId);
  else registry.set(sessionId, clean);
}

/** The registered extra environment of a session (a copy), or null. */
export function getSessionEnv(sessionId: string): Record<string, string> | null {
  const env = registry.get(sessionId);
  return env ? { ...env } : null;
}

export function clearSessionEnv(sessionId: string): void {
  registry.delete(sessionId);
}

/** Session ids with a registered environment (tests / diagnostics). */
export function sessionEnvIds(): string[] {
  return [...registry.keys()];
}

/** The key of `env` that names `name` — exact, or case-insensitive on Windows (where the environment is). */
function existingKey(env: NodeJS.ProcessEnv, name: string): string {
  if (name in env) return name;
  if (process.platform === 'win32') {
    const upper = name.toUpperCase();
    for (const key of Object.keys(env)) if (key.toUpperCase() === upper) return key;
  }
  return name;
}

/**
 * Merges a registered environment into `base` (mutated and returned): PYTHONPATH is PREPENDED to an existing value
 * with the platform delimiter, NODE_OPTIONS is APPENDED with a space, everything else replaces the base value.
 */
export function mergeSessionEnv<T extends NodeJS.ProcessEnv>(base: T, extra: Record<string, string> | null | undefined): T {
  if (!extra) return base;
  const target: NodeJS.ProcessEnv = base;
  for (const [name, value] of Object.entries(extra)) {
    const key = existingKey(target, name);
    const rule = PATH_LIKE[name.toUpperCase()];
    const current = target[key];
    if (rule && typeof current === 'string' && current.trim() && value.trim()) {
      const sep = rule.separator;
      const v = value.trim();
      // already there as a whole segment (e.g. a merge applied twice) — a value may itself contain the separator
      if (current === v || current.startsWith(v + sep) || current.endsWith(sep + v) || current.includes(sep + v + sep)) continue;
      target[key] = rule.position === 'prepend' ? `${value}${sep}${current}` : `${current}${sep}${value}`;
    } else {
      target[key] = value;
    }
  }
  return base;
}
