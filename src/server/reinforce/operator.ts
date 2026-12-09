import fs from 'node:fs';
import type { GlobalSettings, PermissionMode, ReinforceConfig, ReinforceRun, ServerEvent, Session } from '../../shared/protocol';
import type { EnvironmentProcessState } from '../../shared/reinforce';
import type { RunThreadEntry } from '../../shared/reinforceThread';
import type { RunInput, RunOutcome } from '../agent/types';
import type { OllamaClient } from '../ollama/types';
import { formatSignalSummary } from '../../shared/reinforceSignals';
import { errorMessage } from '../security';
import { autopilotEnabled, formatDelay } from './autopilot';
import type { ReinforceSessionStore } from './engine';
import type { StoredRun } from './store';
import { appendEvent, appendThreadEntry, clipText, findThreadEntry } from './thread';
import { kindOf } from './validate';

/**
 * Run operator agent (SPEC-PHASE3.md §11.1): every Reinforce run gets a hidden Code session (origin
 * `reinforce_operator`) that answers the run chat with tools — the standard coding tools plus the run_* tools
 * (runControlTools.ts). {@link RunOperator} owns that session and the chat turns: one turn at a time per run (later
 * messages wait in a queue), each tracked as an `operator_turn` thread entry that follows the session run's outcome.
 * When the run can't use an agent (no folder, no model, a model without native tool support) the message is answered
 * by the JSON coordinator instead, with a notice.
 */

export const OPERATOR_USER_MESSAGE_HEADING = "# The user's message";
const DEFAULT_POLL_MS = 100;
const DEFAULT_MODEL_LOOKUP_TIMEOUT_MS = 10_000;
const SHUTDOWN_WAIT_MS = 3000;
const RECENT_EVENTS = 8;

/** The operator uses the builder model, then the judge model, then the default code model. */
export function operatorModelOf(config: ReinforceConfig, settings: Pick<GlobalSettings, 'defaultCodeModel'>): string {
  return config.builderModel.trim() || (config.judgeModel ?? '').trim() || (settings.defaultCodeModel ?? '').trim();
}

export function operatorPermissionMode(config: ReinforceConfig): PermissionMode {
  return config.yolo ? 'bypass' : 'default';
}

export function operatorSessionTitle(run: ReinforceRun): string {
  return clipText(`Operator · ${run.title}`, 200);
}

// ───────────────────────────── prompt parts ─────────────────────────────

/** The "# You operate a Reinforce run" block (first part of every operator user message). */
export function operatorInstructions(run: ReinforceRun): string {
  const live = kindOf(run.config) === 'live';
  const lines = [
    '# You operate a Reinforce run',
    `You are the operator of the Somnus AI DevTool Reinforce run "${clipText(run.title, 120)}" (${live ? 'LIVE' : 'GOAL'}) in the project folder ${run.config.workspace || '(not chosen yet)'}. The user talks to you in the run chat.`,
    '- See and control the run with the run tools: `run_status` (state, metrics, console output), `run_control` (start, pause, resume, stop' +
      (live ? ', learn_now, promote, rollback, approve_reward' : '') +
      ') and `run_config` (change settings)' +
      (live
        ? ', and `run_reset_budget` (wipe the paper account back to its starting budget through env_client.reset() — when the policy drained it and orders are rejected for insufficient cash; {"cash": 1000} also saves that amount as live.budgetCash).' +
          " While the run's base (mission, round length, entries per round, base facts, reward rules) is locked, `run_config` only records changes of it as proposals for the user — give the evidence in `reason` and keep working with the current base." +
          ' When the user asks for more data (news, funding, order flow, another price feed …), add a data source with `run_config` {"patch": {"live": {"dataSources": [...]}}} — the catalogue ids in the tool description work as-is, any other key-less http JSON or RSS URL too; the values arrive in every observation under context.<id>. Old data to learn from goes into live.history.'
        : '.'),
    "- The run's environment processes (long-running programs it needs, e.g. a local server started with `npm start`) are managed consoles: use `run_environment` to see their status and logs, start / stop / restart them, or define them (action \"define\"). Don't start a second copy with start_process or run_command.",
    '- After editing code a running environment process uses, restart it with run_environment "rebuild" (runs the declared buildCommand where code changed, then restarts) or "restart" — the run does this automatically after builder sessions, not after your own edits. A process that reloads code by itself is marked hotReload and is never restarted for code changes. Put tunable parameters into a params.json read at startup (policies: params.json in the version folder, re-read every 10 s) so tuning needs no rebuild.',
    "- You may read and edit any file in the project folder. First read the project's own rules and docs (README, AGENTS.md, CLAUDE.md, docs/) and follow them, e.g. where learning code belongs or which files must not change.",
    '- When the user asks to run, start, try or open the project, call `run_project` (it finds the command itself) and answer with the URL or the output; when nothing can be run yet, say what is missing.',
    live
      ? '- Before changing files the live engine uses (the reward function, the feed adapter, a policy version that is not promoted yet), pause the run with run_control; verify the change (reward tests, a feed test, a dry run); then resume the run. Never edit a promoted policy version folder (the champion or a retired version) in place — it is frozen once promoted: a change to how the run trades belongs in the next policy version, and the user message is already queued as an instruction for the next improvement cycle (run_control learn_now starts one right away). Do not pause the run while an improvement cycle is building a version (run_status says so) — a pause discards that version.'
      : '- Before changing project files while the run is building or evaluating, pause the run with run_control; verify the change; then resume it.',
    '- Never kill processes by name or image (no `taskkill /IM`, `Stop-Process -Name`, `pkill`, `killall`): stop only processes you started, by their id, or use run_environment.',
    `- The user's message is also kept as an instruction for the ${live ? 'next improvement cycle' : 'next iteration'} — unless it is a plain question. When the message only asks something or needs no builder work (a status question, a request for an explanation), call run_control {"action": "drop_instruction"} so the builder does not receive it as a task; when a question is really a request to change the run (e.g. "could it trade less often?"), leave the instruction in place and say so.`,
    ...(autopilotEnabled(run.config)
      ? [
          '- The run is on AUTOPILOT: it retries failed cycles with back-off (switching to a fallback builder model after repeated model failures), self-heals its feed and environment, and resumes by itself after a restart. Never stop it because of a transient failure — only when the user asks. `run_status` shows the retry state, the fallback model and the instruction impact table (steps and trades since each applied instruction).',
        ]
      : []),
    '- Work in small, verified steps. Answer briefly, in the language of the user: what you did, what you found, and what happens next.',
  ];
  return lines.join('\n');
}

function formatNumber(n: number | null | undefined): string {
  if (n === null || n === undefined || !Number.isFinite(n)) return 'n/a';
  return Number.isInteger(n) ? String(n) : n.toPrecision(4).replace(/\.?0+$/, '');
}

function ago(at: number | null, now: number): string {
  if (at === null) return 'never';
  const s = Math.max(0, Math.round((now - at) / 1000));
  if (s < 120) return `${s} s ago`;
  if (s < 7200) return `${Math.round(s / 60)} min ago`;
  return `${Math.round(s / 3600)} h ago`;
}

export interface RunBriefOptions {
  /** current environment process states (the manager's, else run.environment) */
  states: readonly EnvironmentProcessState[];
  /** console output tail of an environment process (run_status) */
  logs?(processId: string): string;
  /** trailing console lines per process when `logs` is given (default 20) */
  consoleLines?: number;
  /** pending instruction ids left out of the brief (e.g. the message being answered) */
  excludePending?: ReadonlySet<string>;
  now?: number;
}

function eventLine(run: ReinforceRun, e: RunThreadEntry): string | null {
  switch (e.kind) {
    case 'event':
      return `[${e.event}] ${clipText(e.text, 240)}`;
    case 'policy':
      return `[policy v${e.version} ${e.status}] ${clipText(e.text, 240)}`;
    case 'iteration': {
      if (e.stage === 'started') return `[iteration #${e.index} started]`;
      const it = run.iterations.find((x) => x.index === e.index);
      return `[iteration #${e.index} finished: ${it?.score ? `score ${it.score.total}` : 'not scored'}${it?.error ? `, error: ${clipText(it.error, 160)}` : ''}]`;
    }
    case 'learnings':
      return `[learnings] ${clipText(e.items.join(' | '), 240)}`;
    default:
      return null;
  }
}

/** Compact Markdown brief of a run: state, environment, metrics or scores, waiting instructions, recent events. */
export function buildRunBrief(run: ReinforceRun, opts: RunBriefOptions): string {
  const now = opts.now ?? Date.now();
  const cfg = run.config;
  const live = kindOf(cfg) === 'live';
  const out: string[] = [];

  out.push(
    [
      `## Run`,
      `- ${clipText(run.title, 120)} · ${live ? 'LIVE' : 'GOAL'} · status **${run.status}** · phase ${run.phase}${run.phaseDetail ? ` (${clipText(run.phaseDetail, 200)})` : ''}`,
      `- Project folder: ${cfg.workspace ? `\`${cfg.workspace}\`` : 'not chosen yet'} · builder model: ${cfg.builderModel || 'none'} · YOLO ${cfg.yolo ? 'on' : 'off'}`,
      run.runPlan?.summary ? `- How to run (detected): ${clipText(run.runPlan.summary, 400)}` : '',
      live ? `- Objective: ${clipText(cfg.live?.objective ?? cfg.goal, 300)}` : `- Goal: ${clipText(cfg.goal, 300)}`,
      run.stopReason ? `- Stop reason: ${clipText(run.stopReason, 300)}` : '',
    ]
      .filter(Boolean)
      .join('\n'),
  );

  const specs = cfg.environment ?? [];
  const states = new Map(opts.states.map((s) => [s.id, s]));
  const envLines: string[] = ['## Environment processes'];
  if (!specs.length && !opts.states.length) {
    envLines.push('- None defined. If the run needs a program running (e.g. a local server), define it with run_environment action "define".');
  }
  const ids = [...new Set([...specs.map((p) => p.id), ...opts.states.map((s) => s.id)])];
  const consoleLines = opts.consoleLines ?? 20;
  for (const id of ids) {
    const spec = specs.find((p) => p.id === id);
    const state = states.get(id);
    const head = spec
      ? `**${spec.name}** (id \`${id}\`, \`${clipText(spec.command, 100)}\`${spec.cwd ? ` in \`${spec.cwd}\`` : ''}${spec.readyUrl ? `, ready URL ${spec.readyUrl}` : ''}${
          spec.buildCommand ? `, build \`${clipText(spec.buildCommand, 80)}\`` : ''
        }${spec.hotReload ? ', hot reload' : ''})`
      : `**${id}** (no longer defined)`;
    const status = state
      ? [
          state.status,
          state.external ? 'already running outside the app' : '',
          state.pid ? `pid ${state.pid}` : '',
          state.restarts ? `${state.restarts} restart${state.restarts === 1 ? '' : 's'}` : '',
          state.lastStartedAt ? `started ${ago(state.lastStartedAt, now)}` : '',
          state.lastExitCode !== null ? `last exit code ${state.lastExitCode}` : '',
          state.codeChanged ? `code changed since start${state.changedFiles ? ` (${state.changedFiles} file${state.changedFiles === 1 ? '' : 's'})` : ''} — run_environment rebuild loads it` : '',
          state.error ? `error: ${clipText(state.error, 300)}` : '',
        ]
          .filter(Boolean)
          .join(' · ')
      : 'stopped';
    envLines.push(`- ${head} — ${status}`);
    if (opts.logs && state?.processId) {
      let tail = '';
      try {
        tail = opts.logs(id).replace(/\s+$/, '');
      } catch {
        tail = '';
      }
      const lines = tail ? tail.split(/\r?\n/).slice(-consoleLines) : [];
      envLines.push(lines.length ? `  Last ${lines.length} console lines:\n\`\`\`\n${lines.map((l) => clipText(l, 400)).join('\n')}\n\`\`\`` : '  (no console output yet)');
    }
  }
  out.push(envLines.join('\n'));

  if (live) {
    const s = run.live;
    const lines = ['## Live'];
    if (!s) {
      lines.push('- Not set up yet.');
    } else {
      const m = s.metrics;
      lines.push(`- Feed: ${m.feedStatus}${m.feedError ? ` — ${clipText(m.feedError, 300)}` : ''} · last observation ${ago(m.lastObservationAt, now)}`);
      lines.push(
        `- Steps ${m.steps} · total reward ${formatNumber(m.totalReward)} · rolling ${formatNumber(m.rollingReward)} · mean ${formatNumber(m.meanReward)} · + rate ${
          m.positiveRate === null ? 'n/a' : `${Math.round(m.positiveRate * 100)}%`
        }`,
      );
      lines.push(
        `- Champion ${s.championVersion !== null ? `v${s.championVersion}` : 'none'} · challenger ${s.challengerVersion !== null ? `v${s.challengerVersion}` : 'none'} · improvement cycle ${s.learning ? 'running' : 'idle'}${
          s.nextLearnAt ? ` · next cycle ${s.nextLearnAt > now ? `in ${Math.round((s.nextLearnAt - now) / 60000)} min` : 'due'}` : ''
        }`,
      );
      lines.push(
        `- Reward function: ${s.rewardFunctionPath ? `\`${s.rewardFunctionPath}\`` : 'not written yet'} · ${s.rewardFunctionApproved ? 'approved' : 'not approved'} · policy folder ${
          cfg.live?.policyDir ? `\`${cfg.live.policyDir}\`` : '`.localclaude/live/policies`'
        } · action mode ${cfg.live?.actionMode ?? 'shadow'}`,
      );
      // §14.1: where the rules came from and whether the reward still measures the objective
      const rules = cfg.live?.rewardRules ?? [];
      const derivedCount = rules.filter((r) => r.source === 'derived').length;
      if (!rules.length) {
        lines.push('- Reward rules: none yet — the run derives them from the objective and the project when it starts (or say "Work out the reward rules again from the objective and the project.").');
      } else {
        const origin = derivedCount === rules.length ? 'derived by the run' : derivedCount ? `${derivedCount} derived by the run, ${rules.length - derivedCount} written by the user` : 'written by the user';
        lines.push(
          `- Reward rules: ${rules.length} (${origin})${s.derivedRules ? ` — derived ${ago(s.derivedRules.at, now)}${s.derivedRules.sources.length ? ` from ${clipText(s.derivedRules.sources.join(', '), 160)}` : ''}: ${clipText(s.derivedRules.explanation, 300)}` : ''}`,
        );
        for (const r of rules.slice(0, 8)) {
          lines.push(`  - ${r.sign} ${clipText(r.description, 120)} (weight ${r.weight}${r.source === 'derived' ? ', derived' : ''})${r.definition ? ` — measured as: ${clipText(r.definition, 200)}` : ''}`);
        }
      }
      if (s.rewardAudit) {
        lines.push(
          `- Reward audit (${ago(s.rewardAudit.at, now)}): **${s.rewardAudit.verdict}** — ${clipText(s.rewardAudit.note, 300)}${s.rewardAudit.rebaselined ? ' (the rules were revised and every version re-scored with the new reward)' : ''}`,
        );
      }
      // §15.1: the environment interface (client + notes) and its smoke state
      const iface = s.environmentInterface;
      if (iface) {
        lines.push(
          `- Environment interface: \`${iface.clientPath}\` + \`${iface.notesPath}\` · smoke ${iface.smokeOk ? 'OK' : 'FAILED'} (${ago(iface.at, now)})${
            iface.smokeDetail ? ` — ${clipText(iface.smokeDetail, 200)}` : ''
          }${iface.summary ? ` · ${clipText(iface.summary, 200)}` : ''}`,
        );
      } else if (s.championVersion === null) {
        lines.push('- Environment interface: not built yet (setup stage 0 writes env_client, env_smoke and ENVIRONMENT.md when the run has an environment API).');
      }
      // §21.2: what the run measured from the history and its own rounds
      if (s.evidence) {
        const episodes = s.evidence.sources.reduce((n, src) => n + src.episodes, 0);
        lines.push(
          `- Evidence: ${clipText(s.evidence.findings[0] ?? s.evidence.adapterDetail ?? 'nothing measured yet', 300)} (${episodes} episode${episodes === 1 ? '' : 's'}${
            s.evidence.adapterOk ? '' : ' — the history adapter is not working'
          }; report \`${s.evidence.reportPath}\`)`,
        );
      }
      for (const v of s.versions.slice(-6)) {
        lines.push(
          `  - v${v.version} ${v.status}${v.approach ? ` — ${clipText(v.approach, 100)}` : ''}${
            v.replayReward !== null ? ` — replay ${formatNumber(v.replayReward)} vs ${formatNumber(v.baselineReplayReward)}` : ''
          }${v.liveSteps ? ` — live ${formatNumber(v.liveReward)} over ${v.liveSteps} steps` : ''}${v.error ? ` — error: ${clipText(v.error, 200)}` : ''}`,
        );
      }
    }
    out.push(lines.join('\n'));
  } else {
    const done = run.iterations.filter((it) => it.index >= 1);
    const lines = [
      '## Progress',
      `- Iterations ${done.length} of ${cfg.maxIterations} · best score ${run.bestScore ?? 'n/a'}${run.bestIteration !== null ? ` (#${run.bestIteration})` : ''} · target ${cfg.targetScore}`,
    ];
    const last = run.iterations[run.iterations.length - 1];
    if (last) {
      const failing = last.score?.results.filter((r) => r.passed === false).map((r) => r.label) ?? [];
      lines.push(
        `- Latest: #${last.index} ${last.phase}${last.score ? ` · score ${last.score.total}${last.delta !== null ? ` (${last.delta >= 0 ? '+' : ''}${formatNumber(last.delta)})` : ''}` : ''}${
          last.kept === false ? ' · reverted' : ''
        }${failing.length ? ` · failing: ${clipText(failing.join(', '), 200)}` : ''}${last.error ? ` · error: ${clipText(last.error, 200)}` : ''}`,
      );
    }
    // §20: what the run's own audit found in the builder's work, and which requirements are not met yet
    const audited = [...run.iterations].reverse().find((it) => it.audit);
    if (audited?.audit) {
      const a = audited.audit;
      const top = a.findings.filter((f) => f.severity !== 'info').slice(0, 5);
      lines.push(
        `- Audit of #${audited.index}: ${a.blocking ? 'BLOCKED (proven problems — reverted / not the best)' : top.length ? `−${a.penalty} points` : 'no problems found'}${
          a.reviewer?.verdict ? ` · reviewer: ${a.reviewer.verdict}` : ''
        }`,
      );
      for (const f of top) lines.push(`  - [${f.severity}] ${f.file ? `${f.file}${f.line ? `:${f.line}` : ''} — ` : ''}${clipText(f.message, 200)}`);
    }
    const reqs = audited?.audit?.requirements ?? [];
    const open = reqs.filter((r) => r.status === 'unmet' || r.status === 'partial');
    if (reqs.length) {
      lines.push(`- Requirements: ${reqs.filter((r) => r.status === 'met').length} of ${reqs.length} met${open.length ? ` · open: ${clipText(open.map((r) => `${r.text} (${r.status})`).join('; '), 400)}` : ''}`);
    } else if (run.requirements?.items.length) {
      lines.push(`- Requirements (not rated yet): ${clipText(run.requirements.items.map((r) => r.text).join('; '), 400)}`);
    }
    out.push(lines.join('\n'));
  }

  out.push(autopilotSection(run, now));
  const impact = instructionImpactSection(run, now);
  if (impact) out.push(impact);
  const signals = championSignalSection(run);
  if (signals) out.push(signals);

  const pending = (run.pendingInstructions ?? []).filter((p) => !opts.excludePending?.has(p.id));
  if (pending.length) {
    out.push(`## Instructions waiting for the ${live ? 'next improvement cycle' : 'next iteration'}\n${pending.slice(-8).map((p) => `- ${clipText(p.text, 300)}`).join('\n')}`);
  }

  const events = (run.thread ?? [])
    .map((e) => eventLine(run, e))
    .filter((l): l is string => l !== null)
    .slice(-RECENT_EVENTS);
  if (events.length) out.push(`## Recent run events (oldest first)\n${events.map((l) => `- ${l}`).join('\n')}`);
  return out.join('\n\n');
}

/** §13.1.7: autopilot state — retries per stage, the next retry, fallback model, last self-heal, boot resume, declared delay. */
function autopilotSection(run: ReinforceRun, now: number): string {
  const on = autopilotEnabled(run.config);
  const s = run.autopilotState;
  const lines = ['## Autopilot', `- ${on ? 'On — retries failed cycles, self-heals the feed and environment, resumes after restarts; only STOP ends the run' : 'Off — the run pauses after a restart and stops after repeated failures'}`];
  if (s) {
    const retries = Object.entries(s.retries).filter(([, n]) => n > 0);
    if (retries.length) lines.push(`- Failed attempts: ${retries.map(([stage, n]) => `${stage} ×${n}`).join(', ')}`);
    if (s.nextRetryAt !== null) {
      const wait = s.nextRetryAt - now;
      lines.push(`- Next retry ${wait > 0 ? `in ${formatDelay(wait)}` : 'due now'}${s.nextRetryReason ? ` — ${clipText(s.nextRetryReason, 300)}` : ''}`);
    } else if (s.nextRetryReason) {
      lines.push(`- Last failure: ${clipText(s.nextRetryReason, 300)}`);
    }
    if (s.fallbackBuilderModel) lines.push(`- Fallback builder model in use: \`${s.fallbackBuilderModel}\` (configured: \`${run.config.builderModel || 'none'}\`)`);
    if (s.lastSelfHealAt !== null) lines.push(`- Last self-heal ${ago(s.lastSelfHealAt, now)}${s.lastSelfHealText ? `: ${clipText(s.lastSelfHealText, 300)}` : ''}`);
    if (s.resumedOnBootAt !== null) lines.push(`- Resumed automatically after a restart ${ago(s.resumedOnBootAt, now)}`);
    if (s.declaredRewardDelay !== null) {
      const auto = run.config.live?.rewardDelayAuto !== false;
      lines.push(`- Reward delay declared by the reward module: ${s.declaredRewardDelay} step${s.declaredRewardDelay === 1 ? '' : 's'}${auto ? ' (in use)' : ` (not used — the configured ${run.config.live?.rewardDelaySteps ?? '?'} applies)`}`);
    }
  }
  return lines.join('\n');
}

/** §12.3: what happened since each applied instruction — real counters, so "did that change anything" has an answer. */
function instructionImpactSection(run: ReinforceRun, now: number): string | null {
  const applied = run.appliedInstructions ?? [];
  if (!applied.length) return null;
  const impact = new Map((run.instructionImpact ?? []).map((i) => [i.instructionId, i]));
  const rows = applied.slice(-12).map((a) => {
    const i = impact.get(a.id);
    const counters =
      a.sinceVersion === null || !i
        ? ''
        : ` — ${i.stepsSince} step${i.stepsSince === 1 ? '' : 's'} since, ${i.tradesSince} trade${i.tradesSince === 1 ? '' : 's'}${i.lastTradeAt !== null ? ` (last ${ago(i.lastTradeAt, now)})` : i.stepsSince ? ' (none yet)' : ''}`;
    return `- "${clipText(a.text, 200)}" — applied in ${a.appliedIn}${a.sinceVersion !== null ? ` (since v${a.sinceVersion})` : ''}${counters}`;
  });
  return `## Instruction impact (steps and trades of the champion since each instruction was applied)\n${rows.join('\n')}`;
}

/** §12.2: what the champion currently trades on. */
function championSignalSection(run: ReinforceRun): string | null {
  const live = run.live;
  if (!live || live.championVersion === null) return null;
  const champion = live.versions.find((v) => v.version === live.championVersion);
  const summary = champion?.signalSummary;
  if (!champion || !summary?.length) return null;
  let text = '';
  try {
    text = formatSignalSummary(summary).trim();
  } catch {
    text = '';
  }
  if (!text) text = summary.map((s) => `- ${s.name}${s.weight !== null ? ` (weight ${s.weight})` : ''}${s.role ? ` — ${s.role}` : ''}`).join('\n');
  return `## Champion v${champion.version} — signals it trades on (most important first)\n${clipText(text, 2000)}`;
}

/** The operator session's user message for one chat message: instructions, run brief, the user's text. */
export function composeOperatorMessage(run: ReinforceRun, userText: string, brief: string): string {
  return `${operatorInstructions(run)}\n\n# Run brief\n${brief}\n\n${OPERATOR_USER_MESSAGE_HEADING}\n${userText}`;
}

// ───────────────────────────── turns ─────────────────────────────

/** The parts of RunManager the operator needs. */
export interface OperatorRunManager {
  start(sessionId: string, input: RunInput): Promise<RunOutcome>;
  abort(sessionId: string): boolean;
  isRunning(sessionId: string): boolean;
}

export interface RunOperatorDeps {
  getEntry(runId: string): StoredRun | undefined;
  /** persist + broadcast the run */
  publish(entry: StoredRun): void;
  sessions: ReinforceSessionStore;
  runs: OperatorRunManager;
  getSettings(): GlobalSettings;
  getOllama(): OllamaClient;
  broadcast(event: ServerEvent): void;
  /** the run brief included in a turn (without the answered message's instruction) */
  brief(run: ReinforceRun, excludePending: ReadonlySet<string>): string;
  /** Answer the message with the JSON coordinator instead (the user entry exists); `notice` explains why. */
  fallback(runId: string, userEntryId: string, notice: string): void;
  /** how often a running turn looks for its user message id (default 100 ms) */
  pollMs?: number;
  /** max wait for the model's capabilities (default 10 s) */
  modelLookupTimeoutMs?: number;
}

interface QueuedMessage {
  userEntryId: string;
  text: string;
}

interface Turn {
  runId: string;
  userEntryId: string;
  text: string;
  sessionId: string | null;
  entryId: string | null;
  abortRequested: boolean;
  timer: NodeJS.Timeout | null;
  settled: Promise<void>;
  release(): void;
}

export type OperatorDispatch = 'operator' | 'queued' | 'fallback' | 'gone';

export class RunOperator {
  private readonly active = new Map<string, Turn>();
  private readonly queues = new Map<string, QueuedMessage[]>();
  private closed = false;

  constructor(private readonly deps: RunOperatorDeps) {}

  /** Id of the run's operator session, creating the session when needed (settings follow the run config). */
  ensureSession(run: ReinforceRun): Session {
    const existing = run.operatorSessionId ? this.deps.sessions.get(run.operatorSessionId) : undefined;
    if (existing && existing.origin?.kind === 'reinforce_operator' && existing.origin.runId === run.id) {
      this.syncSession(existing, run);
      return existing;
    }
    const cfg = run.config;
    const settings = this.deps.getSettings();
    const request = (workspace: string | null) => ({
      mode: 'code' as const,
      workspace,
      title: operatorSessionTitle(run),
      settings: {
        model: operatorModelOf(cfg, settings),
        effort: cfg.effort,
        contextWindow: cfg.contextWindow,
        permissionMode: operatorPermissionMode(cfg),
        ...(cfg.libraryIds?.length ? { libraryIds: cfg.libraryIds } : {}),
      },
    });
    let session: Session;
    try {
      session = this.deps.sessions.create(request(cfg.workspace && isDirectory(cfg.workspace) ? cfg.workspace : null), settings);
    } catch {
      session = this.deps.sessions.create(request(null), settings);
    }
    session.origin = { kind: 'reinforce_operator', runId: run.id };
    this.deps.sessions.save(session, { touch: false });
    void this.deps.sessions.flush(session.id).catch(() => undefined);
    try {
      this.deps.broadcast({ type: 'session_updated', summary: this.deps.sessions.summary(session) });
    } catch {
      /* ignore */
    }
    run.operatorSessionId = session.id;
    const entry = this.deps.getEntry(run.id);
    if (entry) this.deps.publish(entry);
    return session;
  }

  /** Keeps an idle operator session in step with the run (folder, model, effort, context, permission mode, title). */
  private syncSession(session: Session, run: ReinforceRun): void {
    if (this.deps.runs.isRunning(session.id)) return;
    const cfg = run.config;
    const settings = this.deps.getSettings();
    let changed = false;
    const workspace = cfg.workspace && isDirectory(cfg.workspace) ? cfg.workspace : session.workspace;
    if (workspace !== session.workspace) {
      session.workspace = workspace;
      changed = true;
    }
    const wanted = {
      model: operatorModelOf(cfg, settings),
      effort: cfg.effort,
      contextWindow: cfg.contextWindow,
      permissionMode: operatorPermissionMode(cfg),
    };
    for (const key of Object.keys(wanted) as (keyof typeof wanted)[]) {
      if (session.settings[key] !== wanted[key]) {
        (session.settings as unknown as Record<string, unknown>)[key] = wanted[key];
        changed = true;
      }
    }
    const libraryIds = cfg.libraryIds ?? [];
    if ((session.settings.libraryIds ?? []).join('|') !== libraryIds.join('|')) {
      if (libraryIds.length) session.settings.libraryIds = [...libraryIds];
      else delete session.settings.libraryIds;
      changed = true;
    }
    const title = operatorSessionTitle(run);
    if (session.title !== title) {
      session.title = title;
      changed = true;
    }
    if (changed) {
      this.deps.sessions.save(session, { touch: false });
      try {
        this.deps.broadcast({ type: 'session_updated', summary: this.deps.sessions.summary(session) });
      } catch {
        /* ignore */
      }
    }
  }

  isBusy(runId: string): boolean {
    return this.active.has(runId) || (this.queues.get(runId)?.length ?? 0) > 0;
  }

  /**
   * Handles a chat message whose `user` entry is already in the thread: starts an operator turn, queues it behind the
   * running turn, or hands it to the coordinator. Resolves once that decision is made (the turn keeps running).
   */
  async handle(runId: string, userEntryId: string, text: string): Promise<OperatorDispatch> {
    if (this.closed) {
      this.deps.fallback(runId, userEntryId, 'Somnus AI DevTool is closing, so the run operator could not take this message.');
      return 'fallback';
    }
    if (this.active.has(runId)) {
      const queue = this.queues.get(runId) ?? [];
      queue.push({ userEntryId, text });
      this.queues.set(runId, queue);
      return 'queued';
    }
    let release!: () => void;
    const settled = new Promise<void>((resolve) => {
      release = resolve;
    });
    const turn: Turn = { runId, userEntryId, text, sessionId: null, entryId: null, abortRequested: false, timer: null, settled, release };
    this.active.set(runId, turn);
    try {
      return await this.begin(turn);
    } catch (err) {
      this.finishTurn(turn);
      this.deps.fallback(runId, userEntryId, `The run operator could not start: ${errorMessage(err)}`);
      return 'fallback';
    }
  }

  /** Why the operator can't take a message for this run right now (null = it can). */
  private async unavailableReason(run: ReinforceRun): Promise<string | null> {
    const cfg = run.config;
    if (!cfg.workspace) {
      return 'The run has no project folder yet, so I answered without tools. Once the folder is set, the run operator can start processes, edit files and control the run.';
    }
    if (!isDirectory(cfg.workspace)) return `The project folder no longer exists (${cfg.workspace}), so I answered without tools.`;
    const model = operatorModelOf(cfg, this.deps.getSettings());
    if (!model) return 'No builder model is selected, so I answered without tools. Choose a tool-capable builder model in SETTINGS to let the run operator act.';
    let info: Awaited<ReturnType<OllamaClient['getModel']>>;
    try {
      info = await withTimeout(Promise.resolve().then(() => this.deps.getOllama().getModel(model)), this.deps.modelLookupTimeoutMs ?? DEFAULT_MODEL_LOOKUP_TIMEOUT_MS);
    } catch (err) {
      return `Ollama did not tell me what \`${model}\` can do (${clipText(errorMessage(err), 160)}), so I answered without tools.`;
    }
    if (!info) return `I couldn't find \`${model}\` in Ollama, so I answered without tools. Choose an installed, tool-capable builder model in SETTINGS to let the run operator act.`;
    if (!info.capabilities.tools) {
      return `\`${model}\` has no native tool support, so I can only answer and change settings. Choose a tool-capable builder model in SETTINGS to let the run operator start processes, edit files and control the run.`;
    }
    return null;
  }

  private async begin(turn: Turn): Promise<OperatorDispatch> {
    const first = this.deps.getEntry(turn.runId);
    if (!first) {
      this.finishTurn(turn);
      return 'gone';
    }
    const problem = await this.unavailableReason(first.run);
    const entry = this.deps.getEntry(turn.runId);
    if (!entry) {
      this.finishTurn(turn);
      return 'gone';
    }
    if (problem || this.closed) {
      this.finishTurn(turn);
      this.deps.fallback(turn.runId, turn.userEntryId, problem ?? 'Somnus AI DevTool is closing, so the run operator could not take this message.');
      return 'fallback';
    }
    const run = entry.run;
    const session = this.ensureSession(run);
    if (this.deps.runs.isRunning(session.id)) {
      this.finishTurn(turn);
      this.deps.fallback(turn.runId, turn.userEntryId, 'The run operator session is still busy, so I answered without tools.');
      return 'fallback';
    }
    const before = session.messages.length;
    const message = composeOperatorMessage(run, turn.text, this.deps.brief(run, new Set([turn.userEntryId])));
    const current = this.deps.getEntry(turn.runId) ?? entry;
    const turnEntry = appendThreadEntry(current.run, { kind: 'operator_turn', sessionId: session.id, userMessageId: '', status: 'running' });
    turn.sessionId = session.id;
    turn.entryId = turnEntry.id;
    this.deps.publish(current);

    let done: Promise<RunOutcome>;
    try {
      done = this.deps.runs.start(session.id, { text: message });
    } catch (err) {
      this.settle(turn, { reason: 'error', error: errorMessage(err) }, before);
      return 'operator';
    }
    turn.timer = setInterval(() => {
      if (this.discoverUserMessage(turn, before)) this.stopPolling(turn);
    }, this.deps.pollMs ?? DEFAULT_POLL_MS);
    turn.timer.unref?.();
    if (turn.abortRequested) this.deps.runs.abort(session.id);
    void Promise.resolve(done)
      .then(
        (outcome) => this.settle(turn, outcome, before),
        (err) => this.settle(turn, { reason: 'error', error: errorMessage(err) }, before),
      )
      .catch((err) => {
        console.error(`[localclaude] run operator turn of run ${turn.runId} could not be settled:`, errorMessage(err));
        this.finishTurn(turn);
      });
    return 'operator';
  }

  private stopPolling(turn: Turn): void {
    if (turn.timer) clearInterval(turn.timer);
    turn.timer = null;
  }

  /** Sets the turn entry's userMessageId once the loop has added the user message. True when known. */
  private discoverUserMessage(turn: Turn, before: number): boolean {
    if (!turn.sessionId || !turn.entryId) return false;
    const entry = this.deps.getEntry(turn.runId);
    const item = entry ? findThreadEntry(entry.run, turn.entryId, 'operator_turn') : undefined;
    if (!entry || !item) return true;
    if (item.userMessageId) return true;
    const session = this.deps.sessions.get(turn.sessionId);
    if (!session) return true;
    const messages = session.messages;
    const found = messages.slice(Math.min(before, messages.length)).find((m) => m.role === 'user');
    if (!found) return false;
    item.userMessageId = found.id;
    this.deps.publish(entry);
    return true;
  }

  private settle(turn: Turn, outcome: RunOutcome, before: number): void {
    this.stopPolling(turn);
    this.discoverUserMessage(turn, before);
    const entry = this.deps.getEntry(turn.runId);
    const item = entry && turn.entryId ? findThreadEntry(entry.run, turn.entryId, 'operator_turn') : undefined;
    if (entry && item) {
      item.status = outcome.reason === 'aborted' ? 'aborted' : outcome.reason === 'error' ? 'error' : 'done';
      if (outcome.reason === 'error') {
        appendEvent(entry.run, 'error', `The run operator stopped with an error: ${clipText(outcome.error ?? 'unknown error', 1000)}`);
      } else if (outcome.reason === 'max_turns') {
        appendEvent(entry.run, 'error', 'The run operator used all of its steps for this message. Send another message to let it continue.');
      }
      this.deps.publish(entry);
    }
    this.finishTurn(turn);
  }

  /** Ends a turn and starts the next queued message of the run. */
  private finishTurn(turn: Turn): void {
    this.stopPolling(turn);
    if (this.active.get(turn.runId) === turn) this.active.delete(turn.runId);
    turn.release();
    if (this.closed) return;
    const queue = this.queues.get(turn.runId);
    const next = queue?.shift();
    if (queue && !queue.length) this.queues.delete(turn.runId);
    if (!next) return;
    if (!this.deps.getEntry(turn.runId)) {
      this.queues.delete(turn.runId);
      return;
    }
    void this.handle(turn.runId, next.userEntryId, next.text).catch((err) => {
      console.error(`[localclaude] run operator could not take a queued message of run ${turn.runId}:`, errorMessage(err));
    });
  }

  /** The user entry the running operator turn answers (null when no turn is running). */
  answering(runId: string): string | null {
    return this.active.get(runId)?.userEntryId ?? null;
  }

  /** Aborts the running operator turn (never the run). False when no turn is running. */
  stop(runId: string): boolean {
    const turn = this.active.get(runId);
    if (!turn) return false;
    turn.abortRequested = true;
    if (turn.sessionId) this.deps.runs.abort(turn.sessionId);
    return true;
  }

  /** Resolves once the run (or every run) has no running or queued operator turn. */
  async idle(runId?: string): Promise<void> {
    for (;;) {
      const turns = runId ? [this.active.get(runId)].filter((t): t is Turn => Boolean(t)) : [...this.active.values()];
      if (!turns.length && !(runId ? this.queues.has(runId) : this.queues.size > 0)) return;
      if (turns.length) await Promise.all(turns.map((t) => t.settled));
      await new Promise<void>((resolve) => setImmediate(resolve));
    }
  }

  /** A deleted run: drop its queue and abort its turn. */
  forget(runId: string): void {
    this.queues.delete(runId);
    this.stop(runId);
  }

  /** Aborts every turn (bounded wait); running turn entries are settled as aborted by the service afterwards. */
  async shutdown(): Promise<void> {
    this.closed = true;
    this.queues.clear();
    const turns = [...this.active.values()];
    for (const turn of turns) {
      turn.abortRequested = true;
      if (turn.sessionId) this.deps.runs.abort(turn.sessionId);
    }
    if (!turns.length) return;
    let timer: NodeJS.Timeout | undefined;
    await Promise.race([
      Promise.allSettled(turns.map((t) => t.settled)),
      new Promise<void>((resolve) => {
        timer = setTimeout(resolve, SHUTDOWN_WAIT_MS);
        timer.unref?.();
      }),
    ]);
    clearTimeout(timer);
    for (const turn of turns) this.stopPolling(turn);
  }
}

function isDirectory(dir: string): boolean {
  try {
    return fs.statSync(dir).isDirectory();
  } catch {
    return false;
  }
}

function withTimeout<T>(promise: Promise<T>, ms: number): Promise<T> {
  return new Promise<T>((resolve, reject) => {
    const timer = setTimeout(() => reject(new Error(`no answer within ${Math.round(ms / 1000)} s`)), ms);
    timer.unref?.();
    promise.then(
      (v) => {
        clearTimeout(timer);
        resolve(v);
      },
      (err) => {
        clearTimeout(timer);
        reject(err);
      },
    );
  });
}
