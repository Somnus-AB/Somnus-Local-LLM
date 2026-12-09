import fs from 'node:fs';
import type { ReinforceRun } from '../../../shared/reinforce';
import { runEnvCall } from './harness';
import { liveLayout, liveRelPaths, type LiveRuntime } from './paths';

/**
 * Paper budget reset of a LIVE run: calls `reset(cash)` of the run's environment interface (`env_client.py|mjs`,
 * SPEC-PHASE3.md §15.1) through the `env_call` harness script, e.g. when a policy drained the paper account and every
 * later order is rejected, or when a new policy version takes over (LiveConfig.resetBudgetOnNewChampion).
 */

export interface BudgetResetResult {
  ok: boolean;
  /** plain-language outcome for the user / the run thread */
  detail: string;
}

/** Default budget of one reset call. */
export const BUDGET_RESET_TIMEOUT_MS = 60_000;
/** A returned value up to this many JSON characters is quoted in the detail. */
const MAX_RESULT_SUMMARY_CHARS = 160;

function originOf(url: string | null | undefined): string | null {
  if (!url) return null;
  try {
    const parsed = new URL(url);
    return parsed.protocol === 'http:' || parsed.protocol === 'https:' ? parsed.origin : null;
  } catch {
    return null;
  }
}

/** The environment's HTTP origin of a run: the first environment spec with a readyUrl, else an http feed's URL; null otherwise. */
export function runEnvironmentUrl(run: ReinforceRun): string | null {
  for (const spec of run.config.environment ?? []) {
    const origin = originOf(spec?.readyUrl);
    if (origin) return origin;
  }
  const feed = run.config.live?.feed;
  return feed?.kind === 'http' ? originOf(feed.url) : null;
}

function resultSummary(value: unknown): string {
  if (value === null || value === undefined) return '';
  let text: string;
  try {
    text = typeof value === 'string' ? value.replace(/\s+/g, ' ').trim() : JSON.stringify(value);
  } catch {
    return '';
  }
  return text && text.length <= MAX_RESULT_SUMMARY_CHARS ? ` The environment answered: ${text}` : '';
}

/** Calls env_client.reset(cash) of the run's environment interface. */
export async function resetEnvironmentBudget(input: {
  runtime: LiveRuntime;
  workspace: string;
  envUrl: string | null;
  cash: number | null;
  timeoutMs?: number;
  signal?: AbortSignal;
}): Promise<BudgetResetResult> {
  const { runtime, workspace, envUrl, cash } = input;
  if (cash !== null && !(typeof cash === 'number' && Number.isFinite(cash) && cash > 0)) {
    return { ok: false, detail: 'The paper budget reset failed: the amount must be a positive number (or empty for the environment default).' };
  }
  const clientFile = liveLayout(workspace, runtime).envClient;
  if (!fs.existsSync(clientFile)) {
    return {
      ok: false,
      detail: `The run has no environment interface yet (${liveRelPaths(runtime).envClient}) — it is built during setup.`,
    };
  }
  const outcome = await runEnvCall({
    runtime,
    workspace,
    clientFile,
    fn: 'reset',
    args: cash === null ? [] : [cash],
    timeoutMs: input.timeoutMs ?? BUDGET_RESET_TIMEOUT_MS,
    signal: input.signal,
    env: { LOCALCLAUDE_ENV_URL: envUrl ?? undefined, LOCALCLAUDE_ACTION_MODE: 'live' },
  });
  if (outcome.missing) {
    return {
      ok: false,
      detail:
        'env_client has no reset() function — the next setup (or a builder session) adds it when the environment documents a reset; until then use the environment\'s own reset (e.g. its dashboard).',
    };
  }
  if (!outcome.ok) return { ok: false, detail: `The paper budget reset failed: ${outcome.error ?? 'unknown error'}` };
  return { ok: true, detail: `Paper budget reset${cash !== null ? ` to $${cash}` : ''}.${resultSummary(outcome.result)}` };
}
