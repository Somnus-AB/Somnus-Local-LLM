import type { GlobalSettings, Session } from '../../shared/protocol';
import type { LiveBudgetResetResult, ProjectRunResult } from '../../shared/reinforce';
import { argInt, argString } from '../tools/shell';
import type { PermissionTarget, ToolContext, ToolDefinition, ToolResult } from '../tools/types';
import { errorMessage } from '../security';

/**
 * Run-control tools of the Reinforce run operator (SPEC-PHASE3.md §11.1). They are offered ONLY to operator sessions
 * (origin `reinforce_operator`) through registerSessionToolProvider; every call acts on that session's run through a
 * {@link RunControlHost} (implemented by the Reinforce service). Results are concise Markdown.
 */

export const RUN_CONTROL_ACTIONS = ['start', 'pause', 'resume', 'stop', 'learn_now', 'promote', 'rollback', 'approve_reward', 'drop_instruction'] as const;
export type RunControlAction = (typeof RUN_CONTROL_ACTIONS)[number];

export const RUN_ENVIRONMENT_ACTIONS = ['status', 'start', 'stop', 'restart', 'rebuild', 'logs', 'define'] as const;
export type RunEnvironmentAction = (typeof RUN_ENVIRONMENT_ACTIONS)[number];

export interface RunEnvironmentArgs {
  processId: string | null;
  tailLines: number;
  processes: unknown;
}

export interface RunControlResult {
  content: string;
  isError?: boolean;
}

/** What the tools need from the Reinforce service. Methods may throw (HttpError); the tools report the message. */
export interface RunControlHost {
  /** The run an operator session belongs to — only when this host owns that run. */
  runIdForSession(sessionId: string): string | null;
  /** True when this host owns the run (a session tool provider only serves its own runs). */
  ownsRun(runId: string): boolean;
  status(runId: string): RunControlResult;
  control(runId: string, action: RunControlAction, version: number | null): Promise<RunControlResult>;
  /**
   * Applies a settings patch. §19: while a LIVE run's base is locked, base fields (live.mission, live.episodeSeconds,
   * live.maxEntriesPerEpisode, live.baseFacts, live.rewardRules) become proposals for the user with `opts.reason`
   * instead of being applied; live.baseLocked can never be turned off here.
   */
  configure(runId: string, patch: unknown, opts?: { reason?: string | null }): Promise<RunControlResult>;
  environmentCommand(runId: string, action: RunEnvironmentAction, args: RunEnvironmentArgs): Promise<RunControlResult>;
  /**
   * LIVE: wipes the run's paper account through env_client.reset(). `cash` (optional) is saved as live.budgetCash
   * first; without it the run's live.budgetCash (else the environment's default) is used.
   */
  resetBudget(runId: string, cash?: number | null): Promise<LiveBudgetResetResult>;
  /**
   * §20 run_project: runs the project as detected (or `command`) — background (managed environment process) for a
   * server, once (exit code + output) for a program that exits, the file URL for a static page. Throws (409) while a
   * GOAL run builds / evaluates. Optional: hosts without it report that the tool is unavailable.
   */
  runProject?(runId: string, opts: { mode?: RunProjectMode; command?: string | null }): Promise<ProjectRunResult>;
}

export const RUN_PROJECT_MODES = ['auto', 'background', 'once'] as const;
export type RunProjectMode = (typeof RUN_PROJECT_MODES)[number];

/** The run_project tool result: outcome, URL, output, console, and the detected plan. */
export function formatProjectRunResult(result: ProjectRunResult): string {
  const lines = [result.detail];
  if (result.url) lines.push(`URL: ${result.url}`);
  if (result.processId) lines.push(`Console: run_environment {"action": "logs", "process_id": "${result.processId}"} (stop it with {"action": "stop", "process_id": "${result.processId}"}).`);
  if (result.output) lines.push(`Output:\n\`\`\`\n${result.output.replace(/```/g, "'''")}\n\`\`\``);
  lines.push(`How to run (detected): ${result.plan.summary}`);
  return lines.join('\n');
}

/** §19: what run_config tells the operator when base fields became proposals. */
export const BASE_LOCKED_NOTICE =
  'The base is locked — recorded as a proposal for the user (Base → Proposed changes); keep working with the current base.';

export const DEFAULT_LOG_TAIL_LINES = 50;
export const MAX_LOG_TAIL_LINES = 2000;

function isPlainObject(v: unknown): v is Record<string, unknown> {
  return typeof v === 'object' && v !== null && !Array.isArray(v);
}

function runIdOrError(host: RunControlHost, ctx: ToolContext): { runId: string } | { error: ToolResult } {
  const runId = host.runIdForSession(ctx.sessionId);
  if (!runId) return { error: { content: 'Error: this session does not operate a Reinforce run (the run may have been deleted).', isError: true } };
  return { runId };
}

async function guarded(work: () => RunControlResult | Promise<RunControlResult>): Promise<ToolResult> {
  try {
    const result = await work();
    return { content: result.content, isError: result.isError === true };
  } catch (err) {
    const refused = (err as { refused?: unknown }).refused;
    const extra = Array.isArray(refused) && refused.length ? ` (refused: ${refused.join(', ')})` : '';
    return { content: `Error: ${errorMessage(err)}${extra}`, isError: true };
  }
}

function actionOf<T extends string>(value: unknown, allowed: readonly T[]): T | null {
  const v = (argString(value) ?? '').trim().toLowerCase().replace(/-/g, '_');
  return (allowed as readonly string[]).includes(v) ? (v as T) : null;
}

export function createRunControlTools(host: RunControlHost): ToolDefinition[] {
  const runStatus: ToolDefinition<Record<string, never>> = {
    name: 'run_status',
    description:
      'Show the Reinforce run you operate: status and phase, environment processes with their last 20 console lines, data feed, reward metrics and policy versions (LIVE) or iterations and scores (GOAL), ' +
      'autopilot state (retries, next retry, fallback builder model, last self-heal, declared reward delay), the instruction impact table (steps and trades since each applied instruction), ' +
      'the champion\'s signal summary, waiting instructions and recent run events. Call it first to see what is going on. Example: {}.',
    parameters: { type: 'object', properties: {} },
    permission: 'read',
    allowedInPlanMode: true,
    describe: () => 'Run status',
    async execute(_args, ctx) {
      const found = runIdOrError(host, ctx);
      if ('error' in found) return found.error;
      return guarded(() => host.status(found.runId));
    },
  };

  const runControl: ToolDefinition<{ action?: unknown; version?: unknown }> = {
    name: 'run_control',
    description:
      'Start, pause, resume or stop the Reinforce run you operate, or manage LIVE policies. Actions: "start" (starts a draft, resumes a paused run, or starts a finished run again), "pause", "resume", "stop" (ends the run), ' +
      '"learn_now" (LIVE: improvement cycle now), "promote" / "rollback" (LIVE: make policy `version` the champion), "approve_reward" (LIVE: approve the generated reward function), ' +
      '"drop_instruction" (the message you are answering is a question or needs no builder work: remove it from the instructions waiting for the next cycle / iteration). ' +
      'Examples: {"action": "pause"}, {"action": "rollback", "version": 2}, {"action": "drop_instruction"}.',
    parameters: {
      type: 'object',
      properties: {
        action: { type: 'string', enum: [...RUN_CONTROL_ACTIONS], description: 'What to do with the run.' },
        version: { type: 'integer', description: 'Policy version for promote / rollback, e.g. 3.' },
      },
      required: ['action'],
    },
    permission: 'execute',
    allowedInPlanMode: false,
    describe: (args) => `Run control: ${argString(args?.action) ?? '?'}`,
    permissionTarget: (args): PermissionTarget => ({
      cls: 'execute',
      rule: 'execute:run_control',
      description: `${argString(args?.action) ?? '?'} the Reinforce run${args?.version !== undefined ? ` (version ${argString(args.version)})` : ''}`,
      label: 'Always allow controlling the run in this session',
    }),
    async execute(args, ctx) {
      const found = runIdOrError(host, ctx);
      if ('error' in found) return found.error;
      const action = actionOf(args.action, RUN_CONTROL_ACTIONS);
      if (!action) return { content: `Error: "action" must be one of ${RUN_CONTROL_ACTIONS.join(', ')}.`, isError: true };
      let version: number | null = null;
      if (action === 'promote' || action === 'rollback') {
        version = argInt(args.version, 0, 0, Number.MAX_SAFE_INTEGER);
        if (version < 1) return { content: `Error: "version" is required for ${action}, e.g. {"action": "${action}", "version": 2}.`, isError: true };
      }
      return guarded(() => host.control(found.runId, action, version));
    },
  };

  const runConfig: ToolDefinition<{ patch?: unknown; reason?: unknown }> = {
    name: 'run_config',
    description:
      'Change settings of the Reinforce run you operate. `patch` holds only the fields to change; LIVE fields go under "live"; lists (checks, environment, live.rewardRules) replace the whole list. ' +
      'While the run is active only these may change: goal, successCriteria, checks, maxIterations, maxMinutes, targetScore, patience, stepsPerIteration, builderModel, judgeModel, effort, contextWindow, keepBest, appStartCommand, appUrl, appReadyPattern, environment, ' +
      'live.objective, live.rewardRules, live.intervalSeconds, live.learnEveryObservations, live.learnEveryMinutes, live.evaluationWindow, live.promoteMarginPct, live.shadowChallenger, live.shadowObservations, live.maxPolicyVersions, live.policyModel, live.decisionTimeoutSeconds, ' +
      'live.rewardDelayAuto, live.mission, live.episodeSeconds, live.maxEntriesPerEpisode, live.resetBudgetOnNewChampion, live.budgetCash, live.baseFacts, live.baseLocked, live.dataSources, live.history (pause the run for others). ' +
      'LIVE base (live.mission, live.episodeSeconds, live.maxEntriesPerEpisode, live.baseFacts, live.rewardRules): while it is locked these are NOT applied — each becomes a proposal the user approves or rejects; say why in `reason`. Only the user can unlock the base. ' +
      'live.dataSources (HOT, the whole list): extra data the engine polls and merges into every observation under context.<id> (+ context.<id>_at) — entries {id, label, kind: "http" | "rss", url, everySeconds (≥ 5), jsonPath?, fields?, maxItems?, sentiment? (rss: the judge model rates the headlines −1…1 with a summary), note?, enabled?}. ' +
      'Key-less catalogue ids you can add as-is (send the full entry, e.g. {"id": "okx_funding", "label": "OKX BTC perpetual funding rate", "kind": "http", "url": "https://www.okx.com/api/v5/public/funding-rate?instId=BTC-USDT-SWAP", "everySeconds": 120, "jsonPath": "data.0", "fields": ["fundingRate", "nextFundingRate", "premium"]}): ' +
      'binance_ticker (24 h BTC/USDT stats), binance_klines_1m (last 15 one-minute candles), okx_funding (perpetual funding rate), okx_open_interest, fear_greed (Fear & Greed index), coinbase_spot (BTC-USD spot), news (CoinDesk RSS, sentiment), news_google (Google News "bitcoin" RSS, sentiment). ' +
      'live.history (HOT, the whole list): old data the run measures its evidence from — entries {id, path (folder or file), note?}. ' +
      'Turning YOLO on and live action mode are left to the user. The result lists applied, proposed and refused fields. Example: {"patch": {"live": {"intervalSeconds": 10}}}.',
    parameters: {
      type: 'object',
      properties: {
        patch: { type: 'object', description: 'The settings to change, e.g. {"maxIterations": 12} or {"live": {"learnEveryMinutes": 15}}.' },
        reason: {
          type: 'string',
          description: 'Why — the evidence. Shown to the user when a base change becomes a proposal, e.g. "config.roundSec in the observations is 900, not 300".',
        },
      },
      required: ['patch'],
    },
    permission: 'execute',
    allowedInPlanMode: false,
    describe: () => 'Change run settings',
    permissionTarget: (args): PermissionTarget => {
      let preview = '';
      try {
        preview = JSON.stringify(args?.patch ?? {});
      } catch {
        preview = '';
      }
      return {
        cls: 'execute',
        rule: 'execute:run_config',
        description: `Change run settings: ${preview.length > 300 ? `${preview.slice(0, 299)}…` : preview}`,
        label: 'Always allow changing run settings in this session',
      };
    },
    async execute(args, ctx) {
      const found = runIdOrError(host, ctx);
      if ('error' in found) return found.error;
      let patch: unknown = args.patch;
      if (typeof patch === 'string') {
        try {
          patch = JSON.parse(patch);
        } catch {
          return { content: 'Error: "patch" must be an object, e.g. {"patch": {"maxIterations": 12}}.', isError: true };
        }
      }
      if (!isPlainObject(patch)) return { content: 'Error: "patch" must be an object, e.g. {"patch": {"maxIterations": 12}}.', isError: true };
      const reason = (argString(args.reason) ?? '').trim() || null;
      return guarded(() => host.configure(found.runId, patch, { reason }));
    },
  };

  const runEnvironment: ToolDefinition<{ action?: unknown; process_id?: unknown; tail_lines?: unknown; processes?: unknown }> = {
    name: 'run_environment',
    description:
      'Manage the environment processes of the Reinforce run you operate — long-running programs the run needs, e.g. a local server started with `npm start`. ' +
      '"status": every process (with "code changed since start" when files under its folder changed); "logs": console output of `process_id` (last `tail_lines`, default 50); "start" / "stop" / "restart": `process_id`, or all processes when omitted; ' +
      '"rebuild": run the buildCommand (if one is declared) and restart ONLY the processes whose code changed since they started — use it after you edited code a running process uses (hotReload processes are left alone, external ones only get a note); ' +
      '"define": replace the process list with `processes` — each {"id", "name", "command", "cwd" (relative, optional), "readyUrl" (local http URL, optional), "readyPattern" (optional), "readyTimeoutSeconds" (5-600), "restartOnExit", "keepRunningWhenPaused", "buildCommand" (optional, e.g. "npm run build" — runs before a restart for code changes), "hotReload" (true = the process reloads code itself, never restart it for code changes)}. ' +
      'Examples: {"action": "logs", "process_id": "desk"}, {"action": "rebuild"}, {"action": "define", "processes": [{"id": "desk", "name": "desk", "command": "npm start", "readyUrl": "http://127.0.0.1:8787/", "buildCommand": "npm run build"}]}.',
    parameters: {
      type: 'object',
      properties: {
        action: { type: 'string', enum: [...RUN_ENVIRONMENT_ACTIONS], description: 'What to do.' },
        process_id: { type: 'string', description: 'Environment process id, e.g. "desk" (see status).' },
        tail_lines: { type: 'integer', description: `Lines of console output for logs (default ${DEFAULT_LOG_TAIL_LINES}).` },
        processes: { type: 'array', items: { type: 'object' }, description: 'For define: the complete list of processes.' },
      },
      required: ['action'],
    },
    permission: 'execute',
    allowedInPlanMode: true,
    describe: (args) => {
      const action = argString(args?.action) ?? '?';
      const id = argString(args?.process_id);
      return `Environment: ${action}${id ? ` ${id}` : ''}`;
    },
    permissionTarget: (args): PermissionTarget => {
      const action = actionOf(args?.action, RUN_ENVIRONMENT_ACTIONS);
      if (action === null || action === 'status' || action === 'logs') return { cls: 'read' };
      const id = argString(args?.process_id);
      return {
        cls: 'execute',
        rule: 'execute:run_environment',
        description:
          action === 'define'
            ? 'Replace the run environment process list'
            : action === 'rebuild'
              ? `Rebuild and restart ${id ? `environment process "${id}"` : 'the environment processes'} whose code changed`
              : `${action} ${id ? `environment process "${id}"` : 'all environment processes'}`,
        label: 'Always allow managing the run environment in this session',
      };
    },
    async execute(args, ctx) {
      const found = runIdOrError(host, ctx);
      if ('error' in found) return found.error;
      const action = actionOf(args.action, RUN_ENVIRONMENT_ACTIONS);
      if (!action) return { content: `Error: "action" must be one of ${RUN_ENVIRONMENT_ACTIONS.join(', ')}.`, isError: true };
      const processId = (argString(args.process_id) ?? '').trim() || null;
      let processes: unknown = args.processes;
      if (typeof processes === 'string') {
        try {
          processes = JSON.parse(processes);
        } catch {
          return { content: 'Error: "processes" must be a list of process objects.', isError: true };
        }
      }
      return guarded(() =>
        host.environmentCommand(found.runId, action, {
          processId,
          tailLines: argInt(args.tail_lines, DEFAULT_LOG_TAIL_LINES, 1, MAX_LOG_TAIL_LINES),
          processes,
        }),
      );
    },
  };

  const runResetBudget: ToolDefinition<{ cash?: unknown }> = {
    name: 'run_reset_budget',
    description:
      "LIVE runs: wipe the paper-trading account of the run's environment back to its starting budget through env_client.reset() — e.g. when the policy drained it and every order is rejected (\"insufficient cash\"). Open positions are closed. " +
      "Without `cash` it resets to the run setting live.budgetCash, else the environment's default; with `cash` that amount is first saved as live.budgetCash, so later automatic resets (a new version taking over) use the same bankroll. " +
      'The result says whether it worked (env_client needs a reset() function — the builder adds it when the environment documents a reset). Examples: {}, {"cash": 1000}.',
    parameters: {
      type: 'object',
      properties: {
        cash: { type: 'number', description: 'Amount to reset the paper account to, e.g. 1000 (optional).' },
      },
    },
    permission: 'execute',
    allowedInPlanMode: false,
    describe: (args) => {
      const cash = cashArg(args?.cash);
      return `Reset paper budget${typeof cash === 'number' ? ` to $${cash}` : ''}`;
    },
    permissionTarget: (args): PermissionTarget => {
      const cash = cashArg(args?.cash);
      return {
        cls: 'execute',
        rule: 'execute:run_reset_budget',
        description: `Wipe the run's paper account${typeof cash === 'number' ? ` back to $${cash}` : ' back to its starting budget'} (open positions are closed)`,
        label: 'Always allow resetting the paper budget in this session',
      };
    },
    async execute(args, ctx) {
      const found = runIdOrError(host, ctx);
      if ('error' in found) return found.error;
      const cash = cashArg(args.cash);
      if (cash === 'invalid') {
        return { content: `Error: "cash" must be an amount greater than 0, e.g. {"cash": 1000} — or leave it out for the run's setting.`, isError: true };
      }
      return guarded(async () => {
        const res = await host.resetBudget(found.runId, cash ?? undefined);
        return { content: res.detail, isError: !res.ok };
      });
    },
  };

  const runProject: ToolDefinition<{ mode?: unknown; command?: unknown }> = {
    name: 'run_project',
    description:
      'Run the project in the run\'s folder the way a developer would — it finds the command itself (package.json scripts, main.py / app.py, Flask / FastAPI / Streamlit / Django, go.mod, Cargo.toml, index.html, the README). ' +
      'mode "auto" (default): a server is started in the background as the environment process "App" (its console is in run_environment / CONSOLES) and the result gives its URL; a program that runs and exits is run once (≤ 120 s) and the result gives the exit code and output; a static page gives its file URL. ' +
      '"background" / "once" force that. `command` overrides the detected command, e.g. "python main.py --demo". Missing Node dependencies are installed first. ' +
      'Refused while a GOAL run is building or evaluating (it starts the app itself for its checks). Examples: {}, {"mode": "once"}, {"command": "npm run dev"}.',
    parameters: {
      type: 'object',
      properties: {
        mode: { type: 'string', enum: [...RUN_PROJECT_MODES], description: 'auto (default), background or once.' },
        command: { type: 'string', description: 'Run this command instead of the detected one, e.g. "node server.mjs".' },
      },
    },
    permission: 'execute',
    allowedInPlanMode: false,
    describe: (args) => {
      const command = argString(args?.command);
      return `Run the project${command ? `: ${command}` : ''}`;
    },
    permissionTarget: (args): PermissionTarget => {
      const command = (argString(args?.command) ?? '').trim();
      const mode = actionOf(args?.mode, RUN_PROJECT_MODES) ?? 'auto';
      return {
        cls: 'execute',
        rule: 'execute:run_project',
        description: `Run the project${command ? `: ${command.length > 200 ? `${command.slice(0, 199)}…` : command}` : ' with the detected command'}${mode !== 'auto' ? ` (${mode})` : ''}`,
        label: 'Always allow running the project in this session',
      };
    },
    async execute(args, ctx) {
      const found = runIdOrError(host, ctx);
      if ('error' in found) return found.error;
      if (!host.runProject) return { content: 'Error: running the project is not available here.', isError: true };
      const rawMode = args.mode;
      const mode = rawMode === undefined || rawMode === null || rawMode === '' ? 'auto' : actionOf(rawMode, RUN_PROJECT_MODES);
      if (!mode) return { content: `Error: "mode" must be one of ${RUN_PROJECT_MODES.join(', ')}.`, isError: true };
      const command = (argString(args.command) ?? '').trim() || null;
      const run = host.runProject.bind(host);
      return guarded(async () => {
        const result = await run(found.runId, { mode, command });
        return { content: formatProjectRunResult(result), isError: !result.ok };
      });
    },
  };

  return [runStatus, runControl, runConfig, runEnvironment, runResetBudget, runProject];
}

/** The `cash` argument of run_reset_budget: a number > 0 ("$1,000" works), null when absent, 'invalid' otherwise. */
function cashArg(value: unknown): number | null | 'invalid' {
  if (value === undefined || value === null || value === '') return null;
  const n = typeof value === 'string' ? Number(value.replace(/[$,\s]/g, '')) : value;
  return typeof n === 'number' && Number.isFinite(n) && n > 0 ? n : 'invalid';
}

/** True for a Reinforce run operator session. */
export function isOperatorSession(session: Pick<Session, 'origin'> | null | undefined): boolean {
  return session?.origin?.kind === 'reinforce_operator';
}

/**
 * Offers the run_* tools to the operator sessions of `host`'s runs through `register` (tools/index.ts
 * registerSessionToolProvider — passed in so this module doesn't load the whole tool registry). Returns the unregister
 * function.
 */
export function registerRunControlTools(
  host: RunControlHost,
  register: (provider: (session: Session, settings: GlobalSettings) => ToolDefinition[]) => () => void,
): () => void {
  const tools = createRunControlTools(host);
  return register((session) => {
    const origin = session.origin;
    return origin?.kind === 'reinforce_operator' && host.ownsRun(origin.runId) ? tools : [];
  });
}
