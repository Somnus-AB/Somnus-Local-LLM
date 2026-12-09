import fsp from 'node:fs/promises';
import path from 'node:path';
import type { GlobalSettings, ReinforceCheck, ReinforceConfig, ReinforceRun, ReinforceSuggestion } from '../../shared/protocol';
import type { EnvironmentProcessSpec, LiveConfig, LiveFeedSource, ReinforceKind, RewardRule } from '../../shared/reinforce';
import { HOT_CONFIG_FIELDS, HOT_LIVE_FIELDS, type RunThreadEntry } from '../../shared/reinforceThread';
import { EFFORTS } from '../config';
import type { OllamaClient } from '../ollama/types';
import { errorMessage } from '../security';
import { autopilotEnabled } from './autopilot';
import { describeDataSourceList, mentionsCrypto, suggestDataSources } from './live/dataSources';
import { policyDirProblem } from './live/paths';
import { deriveRewardRules, type DerivedRewardRules } from './live/ruleDerivation';
import { asObject, asText, asTextList, callModelJson } from './llm';
import { formatDelta, type PromptPair } from './prompts';
import {
  CONFIG_FIELD_LABELS,
  CONFIG_KEYS,
  LIVE_KEYS,
  changedConfigFields,
  clipText,
  configFieldValue,
  deepEqual,
  feedLabel,
  isFinishedStatus,
  sameWorkspace,
} from './thread';
import {
  LIVE_DEFAULTS,
  LIVE_LIMITS,
  REINFORCE_LIMITS,
  kindOf,
  normalizeChecks,
  normalizeEnvironment,
  normalizeFeedSource,
  normalizeReinforceConfig,
  normalizeRewardRules,
} from './validate';
import { inspectWorkspace } from './suggest';

/**
 * Reinforce coordinator (SPEC-PHASE3.md §10.1): the model that answers the user in a run's chat. One JSON-format call
 * turns a message into `{ reply, configPatch, instruction, needsConfirmation, learnNow }`; {@link evaluateConfigPatch}
 * validates patches against what may change in the run's state (HOT fields while running, everything but the
 * structural fields when paused / finished, everything for drafts). {@link draftRun} is the chat-first creation:
 * a description becomes a complete draft config (goal / live detection, suggested checks, feed + reward rules).
 */

function isPlainObject(v: unknown): v is Record<string, unknown> {
  return typeof v === 'object' && v !== null && !Array.isArray(v);
}

// ───────────────────────────── what may change ─────────────────────────────

/** draft = never started (everything); running = HOT fields only; stopped = paused/finished (all but structural fields). */
export type PatchMode = 'draft' | 'running' | 'stopped';

/** Fields that need a new run once a run has started. */
export const STRUCTURAL_FIELDS: ReadonlySet<string> = new Set(['workspace', 'kind', 'live.feed', 'live.runtime']);

export function fieldAllowed(field: string, mode: PatchMode): boolean {
  if (mode === 'draft') return true;
  if (STRUCTURAL_FIELDS.has(field)) return false;
  if (mode === 'stopped') return true;
  if (field.startsWith('live.')) return (HOT_LIVE_FIELDS as readonly string[]).includes(field.slice(5));
  return (HOT_CONFIG_FIELDS as readonly string[]).includes(field);
}

function fieldList(fields: readonly string[]): string {
  const labels = fields.map((f) => CONFIG_FIELD_LABELS[f] ?? f);
  if (labels.length <= 1) return labels.join('');
  return `${labels.slice(0, -1).join(', ')} and ${labels[labels.length - 1]}`;
}

/** Why fields were refused, in plain language. */
export function refusalMessage(refused: readonly string[], mode: PatchMode): string {
  const structural = refused.filter((f) => STRUCTURAL_FIELDS.has(f));
  const other = refused.filter((f) => !STRUCTURAL_FIELDS.has(f));
  const parts: string[] = [];
  if (other.length) {
    parts.push(
      mode === 'running'
        ? `${fieldList(other)} can't change while the run is active — pause it first.`
        : `${fieldList(other)} can't be changed right now.`,
    );
  }
  if (structural.length) parts.push(`${fieldList(structural)} can't change after the run has started — create a new run for that.`);
  return parts.join(' ');
}

export function defaultGoalCheck(goal: string): ReinforceCheck {
  const short = goal.replace(/\s+/g, ' ').trim();
  return {
    id: 'goal',
    kind: 'judge',
    label: 'Meets the goal',
    weight: 2,
    rubric: `How completely and how well the project achieves the goal${short ? `: ${clipText(short, 300)}` : '.'}`,
  };
}

/** True when the checks are still the placeholder of a chat-drafted run (no folder was known yet). */
export function isPlaceholderCheckList(checks: readonly ReinforceCheck[]): boolean {
  return checks.length === 0 || (checks.length === 1 && checks[0].kind === 'judge' && checks[0].id === 'goal');
}

export interface PatchEvaluation {
  /** Changed, allowed fields with their new (normalized) values; `live` holds only the changed LIVE fields. */
  patch: Partial<ReinforceConfig> | null;
  /** The complete validated config with the patch applied (null when nothing changes) */
  next: ReinforceConfig | null;
  /** Changed field paths, e.g. ['maxIterations', 'live.intervalSeconds'] */
  fields: string[];
  /** Field paths that were requested but may not change in this state */
  refused: string[];
  /** Reasons this change should be confirmed by the user before it is applied */
  confirmations: string[];
  /** Validation error of the (allowed part of the) patch */
  error: string | null;
}

export interface EvaluatePatchOptions {
  mode: PatchMode;
  settings: GlobalSettings;
  /** drafts only: allow switching goal ↔ live (coordinator) */
  allowKindChange?: boolean;
}

function pickConfigInput(raw: Record<string, unknown>): Record<string, unknown> {
  const out: Record<string, unknown> = {};
  for (const key of CONFIG_KEYS) if (raw[key] !== undefined) out[key] = raw[key];
  if (isPlainObject(raw.live)) {
    const live: Record<string, unknown> = {};
    for (const key of LIVE_KEYS) if (raw.live[key] !== undefined) live[key] = raw.live[key];
    if (Object.keys(live).length) out.live = live;
  } else if (raw.live !== undefined && raw.live !== null) {
    out.live = raw.live;
  }
  return out;
}

function emptyToNull(v: unknown): unknown {
  return typeof v === 'string' && !v.trim() ? null : v;
}

/** Whether a requested raw value equals the current one (lists / feed normalized first, '' = null, numeric strings). */
function sameRequestedValue(field: string, value: unknown, current: unknown): boolean {
  let candidate: unknown = value;
  try {
    if (field === 'checks') candidate = normalizeChecks(value);
    else if (field === 'live.feed') candidate = normalizeFeedSource(value);
    else if (field === 'live.rewardRules') candidate = normalizeRewardRules(value);
    else if (typeof value === 'string' && typeof current === 'number' && /^-?\d+(?:\.\d+)?$/.test(value.trim())) candidate = Number(value.trim());
    else if (typeof value === 'string') candidate = value.trim();
  } catch {
    return false;
  }
  return deepEqual(emptyToNull(candidate), emptyToNull(current));
}

/** Fields an input would change, judged before full validation (used to refuse fields that may not change). */
function requestedChanges(current: ReinforceConfig, input: Record<string, unknown>): string[] {
  const fields: string[] = [];
  const currentKind = kindOf(current);
  for (const key of Object.keys(input)) {
    if (key === 'live') continue;
    if (key === 'kind') {
      if ((input.kind ?? currentKind) !== currentKind) fields.push('kind');
      continue;
    }
    if (key === 'workspace') {
      const w = typeof input.workspace === 'string' ? input.workspace.trim() : '';
      if (!sameWorkspace(current.workspace, w)) fields.push('workspace');
      continue;
    }
    const field = key === 'goal' && currentKind === 'live' ? 'live.objective' : key;
    const currentValue = field === 'live.objective' ? current.live?.objective : configFieldValue(current, key);
    if (!sameRequestedValue(key, input[key], currentValue)) fields.push(field);
  }
  if (isPlainObject(input.live) && currentKind === 'live') {
    for (const key of Object.keys(input.live)) {
      const field = `live.${key}`;
      if (!sameRequestedValue(field, input.live[key], configFieldValue(current, field))) fields.push(field);
    }
  }
  return [...new Set(fields)];
}

function stripFields(input: Record<string, unknown>, fields: readonly string[]): void {
  for (const f of fields) {
    if (f.startsWith('live.')) {
      if (isPlainObject(input.live)) delete input.live[f.slice(5)];
      if (f === 'live.objective') delete input.goal;
    } else {
      delete input[f];
    }
  }
  if (isPlainObject(input.live) && !Object.keys(input.live).length) delete input.live;
}

function inputFromFields(next: ReinforceConfig, fields: readonly string[]): Record<string, unknown> {
  const out: Record<string, unknown> = {};
  const live: Record<string, unknown> = {};
  for (const f of fields) {
    if (f.startsWith('live.')) live[f.slice(5)] = configFieldValue(next, f);
    else out[f] = configFieldValue(next, f);
  }
  if (Object.keys(live).length) out.live = live;
  return out;
}

function buildPatch(next: ReinforceConfig, fields: readonly string[]): Partial<ReinforceConfig> {
  const patch: Record<string, unknown> = {};
  const live: Record<string, unknown> = {};
  for (const f of fields) {
    if (f === 'kind') {
      patch.kind = kindOf(next);
      patch.goal = next.goal;
      patch.live = next.live ?? null;
      if (kindOf(next) === 'goal') patch.checks = next.checks;
      continue;
    }
    if (f.startsWith('live.')) live[f.slice(5)] = configFieldValue(next, f);
    else patch[f] = configFieldValue(next, f);
  }
  if (Object.keys(live).length && !('live' in patch)) patch.live = live;
  return patch as Partial<ReinforceConfig>;
}

function normalizeKindChange(current: ReinforceConfig, input: Record<string, unknown>, settings: GlobalSettings, target: ReinforceKind): ReinforceConfig {
  const merged: Record<string, unknown> = { ...current, ...input, kind: target };
  const goalText = typeof input.goal === 'string' && input.goal.trim() ? input.goal.trim() : current.goal;
  if (target === 'live') {
    const liveIn = isPlainObject(input.live) ? input.live : {};
    const objective = typeof liveIn.objective === 'string' && liveIn.objective.trim() ? liveIn.objective.trim() : goalText;
    merged.goal = objective;
    merged.live = { ...liveIn, objective, feed: liveIn.feed ?? { kind: 'agent_built', description: objective } };
  } else {
    delete merged.live;
    merged.goal = goalText;
    if (input.checks === undefined && !current.checks.length) merged.checks = [defaultGoalCheck(goalText)];
  }
  return normalizeReinforceConfig(merged, settings, null, { allowEmptyWorkspace: true });
}

function removedItems<T>(before: readonly T[], after: readonly T[], keys: (item: T) => string[]): T[] {
  const present = new Set(after.flatMap(keys));
  return before.filter((item) => !keys(item).some((k) => present.has(k)));
}

function confirmationReasons(current: ReinforceConfig, next: ReinforceConfig, fields: readonly string[]): string[] {
  const reasons: string[] = [];
  if (fields.includes('kind')) reasons.push(`Switches the run to ${kindOf(next).toUpperCase()}.`);
  if (fields.includes('live.actionMode') && next.live?.actionMode === 'live') {
    reasons.push('Live action mode lets the policy cause real side effects (orders, messages, system changes) — you are responsible for what it does.');
  }
  if (fields.includes('yolo') && next.yolo && !current.yolo) reasons.push('YOLO auto-approves every action of the builder, including commands and file changes.');
  if (fields.includes('checks')) {
    const removed = removedItems(current.checks, next.checks, (c) => [`id:${c.id}`, `label:${c.label.trim().toLowerCase()}`]);
    if (removed.length) reasons.push(`Removes check${removed.length === 1 ? '' : 's'}: ${removed.map((c) => c.label).join(', ')}.`);
  }
  if (fields.includes('live.rewardRules')) {
    const removed = removedItems(current.live?.rewardRules ?? [], next.live?.rewardRules ?? [], (r) => [
      `id:${r.id}`,
      `text:${r.sign}${r.description.trim().toLowerCase()}`,
    ]);
    if (removed.length) reasons.push(`Removes reward rule${removed.length === 1 ? '' : 's'}: ${removed.map((r) => `${r.sign === '+' ? '+' : '−'} ${r.description}`).join('; ')}.`);
  }
  return reasons;
}

/**
 * Validates a (partial) config change for a run in `mode`. Unknown keys are ignored; values that are unchanged never
 * count as refused (the settings form may send the whole config). Never throws.
 */
export function evaluateConfigPatch(current: ReinforceConfig, raw: unknown, opts: EvaluatePatchOptions): PatchEvaluation {
  const result: PatchEvaluation = { patch: null, next: null, fields: [], refused: [], confirmations: [], error: null };
  if (!isPlainObject(raw)) {
    result.error = 'config must be an object.';
    return result;
  }
  const input = pickConfigInput(raw);
  if (input.kind !== undefined && input.kind !== null && input.kind !== 'goal' && input.kind !== 'live') {
    result.error = 'config.kind must be one of goal, live.';
    return result;
  }
  if (input.kind === null) delete input.kind;
  const currentKind = kindOf(current);
  const targetKind: ReinforceKind = input.kind === 'live' || input.kind === 'goal' ? input.kind : currentKind;
  const kindChange = targetKind !== currentKind;
  const allowEmptyWorkspace = opts.mode === 'draft';

  if (opts.mode !== 'draft') {
    const refused = requestedChanges(current, input).filter((f) => !fieldAllowed(f, opts.mode));
    if (refused.length) {
      result.refused = refused;
      stripFields(input, refused);
    }
  } else if (kindChange && !opts.allowKindChange) {
    result.error = 'The kind of a run (goal or live) cannot be changed. Create a new run instead.';
    return result;
  }
  if (!Object.keys(input).length) return result;

  let next: ReinforceConfig;
  try {
    next =
      opts.mode === 'draft' && kindChange
        ? normalizeKindChange(current, input, opts.settings, targetKind)
        : normalizeReinforceConfig(input, opts.settings, current, { allowEmptyWorkspace });
  } catch (err) {
    result.error = errorMessage(err);
    return result;
  }

  let fields = changedConfigFields(current, next);
  const late = fields.filter((f) => !fieldAllowed(f, opts.mode));
  if (late.length) {
    result.refused = [...new Set([...result.refused, ...late])];
    fields = fields.filter((f) => fieldAllowed(f, opts.mode));
    if (!fields.length) return result;
    try {
      next = normalizeReinforceConfig(inputFromFields(next, fields), opts.settings, current, { allowEmptyWorkspace });
    } catch (err) {
      result.error = errorMessage(err);
      return result;
    }
    fields = changedConfigFields(current, next).filter((f) => fieldAllowed(f, opts.mode));
  }
  if (!fields.length) return result;
  result.fields = fields;
  result.next = next;
  result.patch = buildPatch(next, fields);
  result.confirmations = confirmationReasons(current, next, fields);
  return result;
}

// ───────────────────────────── coordinator call ─────────────────────────────

export interface CoordinatorDecision {
  reply: string;
  configPatch: Record<string, unknown> | null;
  /** clean imperative instruction for the engine; null = question / settings change only */
  instruction: string | null;
  needsConfirmation: boolean;
  /** LIVE: the user wants an improvement cycle now */
  learnNow: boolean;
}

export const COORDINATOR_SCHEMA = {
  type: 'object',
  properties: {
    reply: { type: 'string', description: 'Short Markdown answer to the user' },
    configPatch: { type: 'object', description: 'Only the settings to change, e.g. {"maxIterations": 12}; {} for none' },
    instruction: { type: 'string', description: 'Imperative instruction for the builder, or "" when there is nothing to do' },
    needsConfirmation: { type: 'boolean' },
    learnNow: { type: 'boolean' },
  },
  required: ['reply', 'configPatch', 'instruction', 'needsConfirmation', 'learnNow'],
} as const;

/** The coordinator uses the run's judge model, then its builder model, then the default code model. */
export function coordinatorModelOf(config: ReinforceConfig, settings: Pick<GlobalSettings, 'defaultCodeModel'>): string {
  return (config.judgeModel ?? '').trim() || config.builderModel.trim() || (settings.defaultCodeModel ?? '').trim();
}

export function parseCoordinatorDecision(value: unknown): CoordinatorDecision {
  const o = asObject(value);
  const reply = asText(o.reply, 8000);
  if (!reply) throw new Error('"reply" must answer the user');
  const configPatch = isPlainObject(o.configPatch) && Object.keys(o.configPatch).length ? o.configPatch : null;
  let instruction = asText(o.instruction, 4000);
  if (/^(?:null|none|n\/a|-|—)$/i.test(instruction)) instruction = '';
  return {
    reply,
    configPatch,
    instruction: instruction || null,
    needsConfirmation: o.needsConfirmation === true,
    learnNow: o.learnNow === true,
  };
}

function promptValue(value: unknown, max = 1500): string {
  if (value === null || value === undefined || value === '') return 'null';
  if (typeof value === 'string') return JSON.stringify(clipText(value, max));
  try {
    return clipText(JSON.stringify(value), max * 2);
  } catch {
    return String(value);
  }
}

function formatNumber(n: number | null | undefined, digits = 4): string {
  if (n === null || n === undefined || !Number.isFinite(n)) return 'n/a';
  return Number.isInteger(n) ? String(n) : n.toPrecision(digits).replace(/\.?0+$/, '');
}

function settingsSection(cfg: ReinforceConfig, mode: PatchMode): string {
  const live = kindOf(cfg) === 'live';
  const lines: string[] = [];
  const add = (field: string, value: unknown) => {
    lines.push(`- ${field} = ${promptValue(value)} [${fieldAllowed(field, mode) ? 'changeable now' : 'fixed'}]`);
  };
  add('workspace', cfg.workspace || null);
  if (!live) {
    add('goal', cfg.goal);
    add('successCriteria', cfg.successCriteria);
    add('checks', cfg.checks);
    add('appStartCommand', cfg.appStartCommand);
    add('appUrl', cfg.appUrl);
    add('appReadyPattern', cfg.appReadyPattern);
  }
  add('environment', cfg.environment ?? []);
  add('builderModel', cfg.builderModel);
  add('judgeModel', cfg.judgeModel);
  add('effort', cfg.effort);
  add('contextWindow', cfg.contextWindow);
  if (!live) {
    add('maxIterations', cfg.maxIterations);
    add('targetScore', cfg.targetScore);
    add('patience', cfg.patience);
    add('keepBest', cfg.keepBest);
  }
  add('maxMinutes', cfg.maxMinutes);
  add('stepsPerIteration', cfg.stepsPerIteration);
  add('yolo', cfg.yolo);
  add('autopilot', autopilotEnabled(cfg));
  if (live && cfg.live) for (const key of LIVE_KEYS) add(`live.${key}`, cfg.live[key]);
  return lines.join('\n');
}

function progressSection(run: ReinforceRun): string {
  const cfg = run.config;
  const lines: string[] = [];
  if (kindOf(cfg) === 'live') {
    const s = run.live;
    if (!s) return '(nothing yet)';
    const m = s.metrics;
    lines.push(
      `Steps: ${m.steps}; rolling reward: ${formatNumber(m.rollingReward)}; mean reward: ${formatNumber(m.meanReward)}; positive rate: ${
        m.positiveRate === null ? 'n/a' : `${Math.round(m.positiveRate * 100)}%`
      }; feed: ${m.feedStatus}${m.feedError ? ` (${clipText(m.feedError, 200)})` : ''}`,
    );
    lines.push(
      `Champion: ${s.championVersion !== null ? `v${s.championVersion}` : 'none'}; challenger: ${s.challengerVersion !== null ? `v${s.challengerVersion}` : 'none'}; improvement cycle running: ${s.learning ? 'yes' : 'no'}`,
    );
    for (const v of s.versions.slice(-6)) {
      lines.push(
        `- v${v.version} ${v.status}${v.approach ? ` — ${clipText(v.approach, 120)}` : ''}${
          v.replayReward !== null ? ` — replay ${formatNumber(v.replayReward)} vs ${formatNumber(v.baselineReplayReward)}` : ''
        }${v.error ? ` — error: ${clipText(v.error, 150)}` : ''}`,
      );
    }
  } else {
    const done = run.iterations.filter((it) => it.index >= 1);
    lines.push(
      `Iterations: ${done.length} of ${cfg.maxIterations}; best score: ${run.bestScore ?? 'n/a'}${
        run.bestIteration !== null ? ` (iteration #${run.bestIteration})` : ''
      }; target: ${cfg.targetScore}`,
    );
    const scored = [...run.iterations].reverse().find((it) => it.score);
    if (scored?.score) {
      const kept = scored.kept === false ? ', reverted' : scored.kept === true ? ', kept' : '';
      lines.push(`Latest score: iteration #${scored.index} — ${scored.score.total}${scored.delta !== null ? ` (${formatDelta(scored.delta)})` : ''}${kept}`);
      const failing = scored.score.results.filter((r) => r.passed === false).map((r) => r.label);
      if (failing.length) lines.push(`Failing checks: ${failing.join(', ')}`);
      if (scored.score.issues.length) lines.push(`Issues:\n${scored.score.issues.slice(0, 5).map((i) => `- ${clipText(i, 200)}`).join('\n')}`);
    }
  }
  if (run.learnings.length) lines.push(`Learnings:\n${run.learnings.slice(-6).map((l) => `- ${clipText(l, 200)}`).join('\n')}`);
  if (run.stopReason) lines.push(`Stop reason: ${clipText(run.stopReason, 400)}`);
  return lines.join('\n');
}

function threadLine(run: ReinforceRun, e: RunThreadEntry, pending: ReadonlySet<string>): string {
  switch (e.kind) {
    case 'user':
      return `User: ${clipText(e.text, 800)}${e.appliedIn ? ` [applied in ${e.appliedIn}]` : pending.has(e.id) ? ' [pending]' : ''}`;
    case 'coordinator':
      return `Coordinator: ${clipText(e.text, 800)}${e.patchState ? ` [settings change ${e.patchState}]` : ''}`;
    case 'event':
      return `[${e.event}] ${clipText(e.text, 300)}`;
    case 'iteration': {
      if (e.stage === 'started') return `[iteration #${e.index} started]`;
      const it = run.iterations.find((x) => x.index === e.index);
      const score = it?.score ? `score ${it.score.total}${it.delta !== null ? ` (${formatDelta(it.delta)})` : ''}` : 'not scored';
      return `[iteration #${e.index} finished: ${score}${it?.kept === false ? ', reverted' : ''}${it?.error ? `, error: ${clipText(it.error, 150)}` : ''}]`;
    }
    case 'policy':
      return `[policy v${e.version} ${e.status}] ${clipText(e.text, 300)}`;
    case 'operator_turn':
      return `[the run operator answered with tools: ${e.status}]`;
    default:
      return `[learnings] ${e.items.map((i) => clipText(i, 200)).join(' | ')}`;
  }
}

function modeRule(mode: PatchMode): string {
  switch (mode) {
    case 'draft':
      return 'The run has not started yet: every setting can change.';
    case 'running':
      return 'The run is active: only settings marked [changeable now] can change; they apply at the next phase boundary. Others need the run to be paused first (the project folder, kind, data feed and runtime need a new run).';
    default:
      return 'The run is paused or finished: every setting can change except the project folder, the kind, the data feed and the runtime (those need a new run).';
  }
}

export interface CoordinatorPromptInput {
  run: ReinforceRun;
  message: string;
  mode: PatchMode;
  /** thread entry ids left out of the conversation excerpt (the message itself and its pending reply) */
  exclude?: ReadonlySet<string>;
  /** installed model names (the coordinator must not invent models) */
  models?: readonly string[];
}

export function buildCoordinatorPrompt(input: CoordinatorPromptInput): PromptPair {
  const { run } = input;
  const cfg = run.config;
  const live = kindOf(cfg) === 'live';
  const finished = isFinishedStatus(run.status);
  const system = [
    'You are the coordinator of a Somnus AI DevTool Reinforce run. The user steers the run by chatting with you.',
    live
      ? 'This is a LIVE run: a policy acts on streaming data, + / − reward rules score its actions, and a builder agent writes better policy versions in improvement cycles (champion / challenger, replay evaluation, optional shadow run).'
      : 'This is a GOAL run: an autonomous loop plans, builds (a coding agent edits the project), evaluates with checks (score 0-100) and learns, iteration after iteration, keeping the best version.',
    'For every message decide:',
    '- "reply": a short, friendly answer in Markdown, in the language of the user. Say what will happen.',
    '- "configPatch": ONLY the settings to change, with the exact field names listed under "Settings". LIVE fields are nested under "live", e.g. {"live": {"intervalSeconds": 10}}. Use {} when no setting should change. Never invent fields or model names. Lists (checks, live.rewardRules) replace the whole list, so repeat every entry that should stay.',
    `- "instruction": the user's request rewritten as one clear imperative instruction for the builder in the ${live ? 'next improvement cycle' : 'next iteration'}. Use "" when the message is only a question, only a settings change, or needs no work.`,
    '- "needsConfirmation": true when the change is large, risky or you are unsure the user wants it (the user then sees an APPLY button); false for small, clearly requested changes.',
    live ? '- "learnNow": true only when the user wants the policy improved right now instead of at the next scheduled cycle.' : '- "learnNow": always false.',
    `State: ${modeRule(input.mode)}`,
    'You cannot start, pause or stop the run — tell the user to use the START / PAUSE / STOP buttons at the top of the chat.',
    finished
      ? 'The run has finished. When the user asks for more work, turn it into an instruction and tell them to press START AGAIN to continue from the best version.'
      : run.status === 'draft'
        ? 'The run has not started: instructions are used in the first iteration / improvement cycle. Tell the user to press START when the setup looks right.'
        : '',
    `Allowed values: effort ∈ {${EFFORTS.join(', ')}}; check kinds: "command" (needs "command"), "http" (needs "url"), "browser" (needs "url" and "rubric"), "judge" (needs "rubric"); reward rules {"sign": "+" or "-", "description", "weight"}; live.policyKind ∈ {auto, code, ml, llm}; live.actionMode ∈ {shadow, live}; live.rewardMode ∈ {code, judge, hybrid}.`,
    'Reply with JSON only: {"reply": "...", "configPatch": {}, "instruction": "", "needsConfirmation": false, "learnNow": false}.',
  ]
    .filter(Boolean)
    .join('\n');
  const pending = new Set((run.pendingInstructions ?? []).map((p) => p.id));
  const exclude = input.exclude ?? new Set<string>();
  const excerpt = (run.thread ?? [])
    .filter((e) => !exclude.has(e.id) && !(e.kind === 'coordinator' && e.pending === true))
    .slice(-20)
    .map((e) => threadLine(run, e, pending));
  const otherPending = (run.pendingInstructions ?? []).filter((p) => !exclude.has(p.id));
  const user = [
    `# Run\nTitle: ${run.title}\nKind: ${live ? 'LIVE' : 'GOAL'}\nStatus: ${run.status}; phase: ${run.phase}${run.phaseDetail ? ` (${clipText(run.phaseDetail, 200)})` : ''}`,
    `# Settings\n${settingsSection(cfg, input.mode)}`,
    input.models?.length ? `# Installed models\n${input.models.slice(0, 60).join(', ')}` : '',
    `# Progress\n${progressSection(run)}`,
    otherPending.length ? `# Instructions waiting for the ${live ? 'next improvement cycle' : 'next iteration'}\n${otherPending.map((p) => `- ${clipText(p.text, 400)}`).join('\n')}` : '',
    `# Recent conversation and events (oldest first)\n${excerpt.length ? excerpt.join('\n') : '(none)'}`,
    `# The user's new message\n${clipText(input.message, 8000)}`,
  ]
    .filter(Boolean)
    .join('\n\n');
  return { system, user };
}

export interface CoordinatorCallOptions extends CoordinatorPromptInput {
  ollama: OllamaClient;
  model: string;
  settings: Pick<GlobalSettings, 'keepAlive'>;
  signal?: AbortSignal;
}

export function callCoordinator(opts: CoordinatorCallOptions): Promise<CoordinatorDecision> {
  const prompt = buildCoordinatorPrompt(opts);
  return callModelJson({
    ollama: opts.ollama,
    model: opts.model,
    system: prompt.system,
    user: prompt.user,
    schema: COORDINATOR_SCHEMA as unknown as Record<string, unknown>,
    keepAlive: opts.settings.keepAlive,
    numCtx: 16384,
    temperature: 0.2,
    signal: opts.signal,
    validate: parseCoordinatorDecision,
  });
}

// ───────────────────────────── environment detection (SPEC-PHASE3 §11.2) ─────────────────────────────

const MAX_DOC_BYTES = 256 * 1024;
const MAX_DOC_FILES = 8;
/** Commands that start a long-lived program (as they appear in project docs). */
const START_COMMAND_RE =
  /^(?:(?:npm|pnpm|bun)\s+(?:start|run\s+[\w:.-]+)|pnpm\s+(?:dev|serve)|yarn\s+(?:start|dev|serve|run\s+[\w:.-]+)|node\s+\S.*|python3?\s+\S.*|py\s+\S.*|uvicorn\s+\S.*|flask\s+run.*|deno\s+(?:task|run)\s+\S.*|docker(?:-compose|\s+compose)\s+up.*|dotnet\s+run.*|go\s+run\s+\S.*|cargo\s+run.*)$/i;
/** Scripts that finish instead of serving. */
const ONE_SHOT_RE = /\b(?:test|tests|build|install|lint|format|typecheck|check|ci|clean|migrate|seed|deploy|publish|setup|--version|--help)\b/i;
const START_WORD_RE = /\b(?:start|starts|run|runs|launch|serve|boot|open)\b/i;
const LOCAL_URL_RE = /\bhttps?:\/\/(?:127\.0\.0\.1|localhost|0\.0\.0\.0|\[::1\])(?::\d{2,5})?(?:\/[^\s`'")<>\]*]*)?/i;

async function readDoc(file: string): Promise<string | null> {
  try {
    const stat = await fsp.stat(file);
    if (!stat.isFile() || stat.size > MAX_DOC_BYTES) return null;
    return (await fsp.readFile(file, 'utf8')).replace(/^﻿/, '');
  } catch {
    return null;
  }
}

function localUrlIn(text: string): string | null {
  const m = LOCAL_URL_RE.exec(text);
  if (!m) return null;
  return m[0].replace(/[.,;:!?]+$/, '').replace('://0.0.0.0', '://127.0.0.1');
}

/** "Start the desk: `npm start`" → "desk"; "- **Run the API server** with `npm run dev`" → "API server". */
function processNameFromLine(before: string): string {
  let t = before.replace(/[*_#>|]/g, ' ').replace(/^\s*(?:[-+]|\d+[.)])\s+/, '');
  if (t.includes(':')) t = t.slice(0, t.lastIndexOf(':'));
  t = t
    .replace(/\b(?:with|using|via|by running|by)\s*$/i, '')
    .replace(/^\s*(?:to\s+)?(?:start|run|launch|serve|boot|open)\s+(?:up\s+)?(?:the|a|an|your)?\s*/i, '')
    .replace(/[\s.,;:()-]+$/g, '')
    .replace(/\s+/g, ' ')
    .trim();
  const words = t.split(' ').filter(Boolean);
  return words.length >= 1 && words.length <= 4 && t.length <= 40 ? t : '';
}

function packageScriptCommand(pm: 'npm' | 'pnpm' | 'yarn' | 'bun', script: string): string {
  if (pm === 'npm') return script === 'start' ? 'npm start' : `npm run ${script}`;
  if (pm === 'yarn') return `yarn ${script}`;
  if (pm === 'pnpm') return script === 'start' ? 'pnpm start' : `pnpm run ${script}`;
  return `bun run ${script}`;
}

/**
 * Derives managed environment processes from a project folder: a start command documented in the README / docs
 * ("Start the desk: `npm start`"), otherwise the package.json `start` / `dev` script; the ready URL is the first local
 * URL near that line (or anywhere in the docs, e.g. `http://127.0.0.1:8787`). Returns [] when nothing is found.
 */
export async function detectEnvironment(workspace: string): Promise<EnvironmentProcessSpec[]> {
  if (!workspace) return [];
  let inspection: Awaited<ReturnType<typeof inspectWorkspace>>;
  try {
    inspection = await inspectWorkspace(workspace);
  } catch {
    return [];
  }
  const docs: string[] = [];
  if (inspection.readme) docs.push(inspection.readme);
  const docFiles = inspection.files.filter((f) => /^docs?\/[^/]+\.(?:md|markdown|txt)$/i.test(f)).slice(0, MAX_DOC_FILES);
  for (const rel of docFiles) {
    const text = await readDoc(path.join(workspace, rel));
    if (text) docs.push(text);
  }

  let found: { name: string; command: string; url: string | null } | null = null;
  for (const doc of docs) {
    const lines = doc.split(/\r?\n/);
    for (let i = 0; i < lines.length && !found; i++) {
      const line = lines[i];
      for (const m of line.matchAll(/`([^`\n]{2,200})`/g)) {
        const command = m[1].trim().replace(/^\$\s+/, '');
        if (!START_COMMAND_RE.test(command) || ONE_SHOT_RE.test(command)) continue;
        const before = line.slice(0, m.index ?? 0);
        if (!START_WORD_RE.test(before) && !/^(?:npm|pnpm|yarn|bun)\s+(?:start|run\s+(?:dev|serve|start))\b/i.test(command)) continue;
        const near = [line.slice((m.index ?? 0) + m[0].length), ...lines.slice(i + 1, i + 6)].join('\n');
        found = { name: processNameFromLine(before), command, url: localUrlIn(near) };
        break;
      }
    }
    if (found) break;
  }
  const docUrl = docs.map(localUrlIn).find((u): u is string => Boolean(u)) ?? null;
  if (!found && inspection.packageJson) {
    const scripts = inspection.packageJson.scripts;
    const script = scripts.start ? 'start' : scripts.dev ? 'dev' : null;
    if (script) {
      const port = /(?:--port[= ]|\s-p\s+|PORT=)(\d{2,5})\b/.exec(scripts[script])?.[1];
      found = {
        name: '',
        command: packageScriptCommand(inspection.packageManager, script),
        url: port ? `http://127.0.0.1:${port}` : null,
      };
    }
  }
  if (!found) return [];
  let packageName = '';
  try {
    const parsed = inspection.packageJson ? (JSON.parse(inspection.packageJson.raw) as { name?: unknown }) : null;
    if (typeof parsed?.name === 'string') packageName = parsed.name.replace(/^@[^/]+\//, '');
  } catch {
    packageName = '';
  }
  const name = found.name || packageName || 'app';
  try {
    return normalizeEnvironment([{ name, command: found.command, readyUrl: found.url ?? docUrl }], workspace);
  } catch {
    return [];
  }
}

export function environmentSummary(specs: readonly EnvironmentProcessSpec[]): string {
  return specs
    .map((p) => `**${p.name}** — \`${clipText(p.command, 80)}\`${p.cwd ? ` in \`${p.cwd}\`` : ''}${p.readyUrl ? ` · ready at ${p.readyUrl}` : ''}`)
    .join('; ');
}

// ───────────────────────────── chat-first drafts ─────────────────────────────

const INTERVAL_RE =
  /\b(?:every|each|once (?:a|an|per|every))\s+(?:(\d+(?:[.,]\d+)?)\s*)?(ms|milliseconds?|s|secs?|seconds?|m|mins?|minutes?|h|hrs?|hours?)\b/i;

function clamp(n: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, n));
}

/** "every 5 seconds" / "each minute" / "every 250 ms" → seconds (clamped to the LIVE limits), or null. */
export function parseIntervalSeconds(text: string): number | null {
  const m = INTERVAL_RE.exec(text);
  if (!m) return null;
  const n = m[1] ? Number(m[1].replace(',', '.')) : 1;
  if (!Number.isFinite(n) || n <= 0) return null;
  const unit = m[2].toLowerCase();
  const factor = unit === 'ms' || unit.startsWith('milli') ? 0.001 : unit.startsWith('h') ? 3600 : unit === 's' || unit.startsWith('sec') ? 1 : 60;
  return clamp(n * factor, LIVE_LIMITS.minIntervalSeconds, LIVE_LIMITS.maxIntervalSeconds);
}

const SIGN_MARKER =
  /(^|[\s,;:(])(\+|−|–|-(?=\s)|plus\b|minus\b|reward(?:ed)?(?=\s+(?:when|if|for)\b)|penali[sz]e[sd]?(?=\s+(?:when|if|for)\b)|punish(?:ed)?(?=\s+(?:when|if|for)\b))/gi;

/** Reward rules from "+ for a correct prediction, − for a wrong one" / "reward when …, penalize when …" statements. */
export function parseRewardStatements(text: string): Omit<RewardRule, 'id'>[] {
  const matches = [...text.matchAll(SIGN_MARKER)];
  const hasPositive = matches.some((m) => /^(?:\+|plus|reward)/i.test(m[2]));
  const rules: Omit<RewardRule, 'id'>[] = [];
  const seen = new Set<string>();
  for (let i = 0; i < matches.length && rules.length < LIVE_LIMITS.maxRules; i++) {
    const m = matches[i];
    const token = m[2].toLowerCase();
    if (token === '-' && !hasPositive) continue; // a Markdown bullet, not a minus
    const sign: '+' | '-' = token === '+' || token === 'plus' || token.startsWith('reward') ? '+' : '-';
    const start = (m.index ?? 0) + m[0].length;
    const end = i + 1 < matches.length ? (matches[i + 1].index ?? text.length) : text.length;
    let description = text.slice(start, end).split(/[.;\n]/)[0];
    description = description
      .replace(/^\s*[:=]?\s*(?:\d+(?:[.,]\d+)?\s*)?(?:points?\s+)?(?:for|when|if)\s+/i, '')
      .replace(/[\s,]+(?:and|but|or)?\s*$/i, '')
      .trim();
    if (description.length < 3) continue;
    const key = `${sign}${description.toLowerCase()}`;
    if (seen.has(key)) continue;
    seen.add(key);
    rules.push({ sign, description: clipText(description, LIVE_LIMITS.maxRuleChars), weight: 1 });
  }
  return rules;
}

/** goal vs live from a description (data over time and + / − outcomes → live). */
export function detectRunKind(text: string): ReinforceKind {
  const t = text.toLowerCase();
  let score = 0;
  if (parseIntervalSeconds(text) !== null) score += 3;
  if (parseRewardStatements(text).some((r) => r.sign === '+') && parseRewardStatements(text).some((r) => r.sign === '-')) score += 3;
  if (/\b(?:stream(?:ing|s)?|real[- ]?time|live data|data feed|price feed|ticks?|observations?|sensor readings?)\b/.test(t)) score += 2;
  if (/\b(?:rewards?|penalt(?:y|ies)|reinforcement learning|policy)\b/.test(t)) score += 1;
  if (/\blearn (?:how )?to\b/.test(t)) score += 1;
  if (/\b(?:build|create|make|implement|fix|refactor|website|web app|app|page|api|component|tests?)\b/.test(t)) score -= 1;
  return score >= 3 ? 'live' : 'goal';
}

export function titleFromText(text: string): string {
  const line = text.split(/\r?\n/).map((l) => l.trim()).find(Boolean) ?? '';
  if (!line) return 'Reinforce run';
  const sentence = line.split(/(?<=[.!?])\s/)[0] || line;
  return sentence.length > 60 ? `${sentence.slice(0, 59).trimEnd()}…` : sentence;
}

export const DRAFT_SCHEMA = {
  type: 'object',
  properties: {
    kind: { type: 'string', enum: ['goal', 'live'] },
    title: { type: 'string' },
    goal: { type: 'string' },
    successCriteria: { type: 'string' },
    live: {
      type: 'object',
      properties: {
        objective: { type: 'string' },
        feedKind: { type: 'string', enum: ['agent_built', 'poll_command', 'stream_command', 'http', 'file', 'replay'] },
        feedDescription: { type: 'string' },
        feedCommand: { type: 'string' },
        feedUrl: { type: 'string' },
        feedPath: { type: 'string' },
        intervalSeconds: { type: 'number' },
        rewardRules: {
          type: 'array',
          items: {
            type: 'object',
            properties: { sign: { type: 'string', enum: ['+', '-'] }, description: { type: 'string' }, weight: { type: 'number' } },
            required: ['sign', 'description'],
          },
        },
        rewardDelaySteps: { type: 'integer' },
        policyKind: { type: 'string', enum: ['auto', 'code', 'ml', 'llm'] },
        runtime: { type: 'string', enum: ['python', 'node'] },
        policyDir: { type: 'string' },
      },
    },
    reply: { type: 'string' },
    missing: { type: 'array', items: { type: 'string' } },
  },
  required: ['kind', 'title', 'goal', 'successCriteria', 'reply', 'missing'],
} as const;

export interface ParsedDraft {
  kind: ReinforceKind | null;
  title: string;
  goal: string;
  successCriteria: string;
  reply: string;
  missing: string[];
  live: {
    objective: string;
    feedKind: string;
    feedDescription: string;
    feedCommand: string;
    feedUrl: string;
    feedPath: string;
    intervalSeconds: number | null;
    rewardRules: Omit<RewardRule, 'id'>[];
    rewardDelaySteps: number | null;
    policyKind: LiveConfig['policyKind'] | null;
    runtime: LiveConfig['runtime'] | null;
    /** where the project wants learning code to live (workspace-relative), '' when not mentioned */
    policyDir: string;
  };
}

/**
 * "Keep learning code under rl/", "policy code lives in src/agents" → the folder the policy versions go to. Only a
 * plain workspace-relative folder is accepted (validated like the config field); '' otherwise.
 */
export function parsePolicyDir(text: string): string {
  const m = /(?:learning|policy|policies|model|rl|agent)\s+(?:code|files?|versions?)\s+(?:must\s+(?:live|be|go|stay)\s+|(?:should\s+)?(?:lives?|belongs?|goes?|stays?)\s+)?(?:under|in|inside|within|into)\s+[`'"]?((?:\.\/)?[A-Za-z0-9_][A-Za-z0-9_./-]*)/i.exec(
    text,
  );
  if (!m) return '';
  const dir = m[1].replace(/[`'".,;:]+$/g, '').replace(/^\.\//, '').replace(/\/+$/, '');
  if (!dir || /^\.\.?$/.test(dir)) return '';
  try {
    return policyDirProblem(dir) ? '' : dir;
  } catch {
    return '';
  }
}

export function parseDraftReply(value: unknown): ParsedDraft {
  const o = asObject(value);
  const goal = asText(o.goal, REINFORCE_LIMITS.maxTextChars);
  if (!goal) throw new Error('"goal" must describe what the run should do');
  const l = isPlainObject(o.live) ? o.live : {};
  const rules: Omit<RewardRule, 'id'>[] = [];
  if (Array.isArray(l.rewardRules)) {
    for (const r of l.rewardRules) {
      if (!isPlainObject(r) || rules.length >= LIVE_LIMITS.maxRules) continue;
      const sign = r.sign === '+' ? '+' : r.sign === '-' || r.sign === '−' ? '-' : null;
      const description = asText(r.description, LIVE_LIMITS.maxRuleChars);
      if (!sign || !description) continue;
      const weight = typeof r.weight === 'number' && Number.isFinite(r.weight) ? clamp(r.weight, 0, 100) : 1;
      rules.push({ sign, description, weight });
    }
  }
  const interval = typeof l.intervalSeconds === 'number' && Number.isFinite(l.intervalSeconds) && l.intervalSeconds > 0
    ? clamp(l.intervalSeconds, LIVE_LIMITS.minIntervalSeconds, LIVE_LIMITS.maxIntervalSeconds)
    : null;
  const delay = typeof l.rewardDelaySteps === 'number' && Number.isInteger(l.rewardDelaySteps) && l.rewardDelaySteps >= 0
    ? Math.min(l.rewardDelaySteps, LIVE_LIMITS.maxRewardDelaySteps)
    : null;
  return {
    kind: o.kind === 'live' ? 'live' : o.kind === 'goal' ? 'goal' : null,
    title: asText(o.title, 200),
    goal,
    successCriteria: asText(o.successCriteria, 4000),
    reply: asText(o.reply, 4000),
    missing: asTextList(o.missing, 5, 300),
    live: {
      objective: asText(l.objective, 4000),
      feedKind: typeof l.feedKind === 'string' ? l.feedKind : '',
      feedDescription: asText(l.feedDescription, 4000),
      feedCommand: asText(l.feedCommand, REINFORCE_LIMITS.maxCommandChars),
      feedUrl: asText(l.feedUrl, 4000),
      feedPath: asText(l.feedPath, 4000),
      intervalSeconds: interval,
      rewardRules: rules,
      rewardDelaySteps: delay,
      policyKind: l.policyKind === 'auto' || l.policyKind === 'code' || l.policyKind === 'ml' || l.policyKind === 'llm' ? l.policyKind : null,
      runtime: l.runtime === 'python' || l.runtime === 'node' ? l.runtime : null,
      policyDir: (() => {
        const dir = asText(l.policyDir, 500).replace(/^\.\//, '').replace(/\/+$/, '');
        return dir && !policyDirProblem(dir) ? dir : '';
      })(),
    },
  };
}

/** The drafted feed; concrete commands / URLs / paths are only used when they literally appear in the user's text. */
export function draftFeed(parsed: ParsedDraft['live'], userText: string): LiveFeedSource {
  const mentioned = (value: string) => value.length > 0 && userText.toLowerCase().includes(value.toLowerCase());
  const attempt = (raw: unknown): LiveFeedSource | null => {
    try {
      return normalizeFeedSource(raw);
    } catch {
      return null;
    }
  };
  let feed: LiveFeedSource | null = null;
  switch (parsed.feedKind) {
    case 'poll_command':
    case 'stream_command':
      if (mentioned(parsed.feedCommand)) feed = attempt({ kind: parsed.feedKind, command: parsed.feedCommand });
      break;
    case 'http':
      if (mentioned(parsed.feedUrl)) feed = attempt({ kind: 'http', url: parsed.feedUrl });
      break;
    case 'file':
    case 'replay':
      if (mentioned(parsed.feedPath)) {
        feed = attempt({ kind: parsed.feedKind, path: parsed.feedPath, format: /\.csv$/i.test(parsed.feedPath) ? 'csv' : 'jsonl' });
      }
      break;
    default:
      break;
  }
  return feed ?? { kind: 'agent_built', description: clipText(parsed.feedDescription || userText.trim(), REINFORCE_LIMITS.maxTextChars) };
}

export function buildDraftPrompt(input: { text: string; workspace: string; kind: ReinforceKind | null }): PromptPair {
  const system = [
    "You set up a run of Somnus AI DevTool Reinforce from the user's description. There are two kinds:",
    '- "goal": build or improve a software project in a folder. A coding agent works in iterations, automated checks score every version 0-100, and the loop keeps the best version.',
    '- "live": learn to act on streaming data. A policy decides on every observation (data arriving every X seconds), + / − reward rules score its actions, and a builder agent writes better policy versions from the experience.',
    input.kind
      ? `The user chose the kind "${input.kind}".`
      : 'Choose "live" when the user describes data arriving over time and what counts as a good (+) or bad (−) outcome; otherwise choose "goal".',
    'Fill in "title" (at most 60 characters), "goal" (a clear, complete goal that keeps every requirement of the user) and "successCriteria" (how to tell the result is good; "" for live runs).',
    'For live runs also fill "live": "objective" (what to learn, e.g. "trade the 5-minute market profitably" — without a leading "learn how to"); the data feed — "feedKind" "agent_built" with a precise "feedDescription", unless the user gave an exact command, URL or file path (then poll_command / stream_command / http / file / replay with exactly that value in feedCommand / feedUrl / feedPath); "intervalSeconds"; "rewardRules" (one rule per + or − statement of the user: sign "+" or "-", a concrete measurable description, weight 1 or 2); "rewardDelaySteps" (observations until an action\'s outcome is known, usually 1); "policyKind" ("auto" unless the user asks for heuristics "code", machine learning "ml" or an LLM "llm"); "runtime" ("python" unless the user wants Node); "policyDir" only when the user says where learning / policy code must live (e.g. "keep learning code under rl/" → "rl"), a plain workspace-relative folder.',
    '"reply": 2-4 friendly sentences to the user, in their language, explaining what the run will do. "missing": short questions only for essential information that cannot be defaulted (for live runs: what counts as + and − when the user did not say). Never ask about the project folder, models or limits — the app handles those.',
    'Reply with JSON only.',
  ].join('\n');
  const user = [`# Description\n${clipText(input.text, REINFORCE_LIMITS.maxTextChars)}`, `# Project folder\n${input.workspace || '(not chosen yet)'}`].join('\n\n');
  return { system, user };
}

function secondsLabel(seconds: number): string {
  if (seconds < 1) return `${Math.round(seconds * 1000)} ms`;
  if (seconds < 120) return `${formatNumber(seconds, 3)} s`;
  if (seconds < 7200) return `${formatNumber(seconds / 60, 3)} min`;
  return `${formatNumber(seconds / 3600, 3)} h`;
}

function checkSummary(c: ReinforceCheck): string {
  return c.kind === 'command' ? `${c.label} (\`${clipText(c.command ?? '', 60)}\`)` : `${c.label} (${c.kind})`;
}

/**
 * What still has to be decided before a drafted run can start (plus the model's own questions). §14.1: reward rules
 * are never a blocker — the run works them out itself.
 */
export function missingEssentials(config: ReinforceConfig, questions: readonly string[] = []): string[] {
  const needs: string[] = [];
  if (!config.workspace.trim()) needs.push('Choose the project folder — use the folder chip or tell me the path.');
  if (!config.builderModel.trim()) needs.push('Choose a builder model in SETTINGS.');
  if (kindOf(config) === 'live' && config.live) {
    if (config.live.policyKind === 'llm' && !(config.live.policyModel ?? '').trim()) needs.push('Choose the model the LLM policy should use.');
  }
  for (const q of questions) {
    if (needs.length >= 5) break;
    if (/\b(?:folder|directory|workspace|model)\b/i.test(q)) continue;
    needs.push(q);
  }
  return needs;
}

export function composeDraftReply(input: {
  config: ReinforceConfig;
  modelReply: string;
  missing: readonly string[];
  suggested: boolean;
  modelProblem: string | null;
  /** the environment was derived from the project folder */
  environmentDetected?: boolean;
  /** §14.1: the rules were derived at draft time (explained in a separate thread entry) */
  derived?: DerivedRewardRules | null;
}): string {
  const cfg = input.config;
  const live = kindOf(cfg) === 'live' && cfg.live;
  const parts: string[] = [];
  parts.push(
    input.modelReply.trim() ||
      (live ? `I drafted a LIVE run that learns: ${clipText(cfg.live!.objective, 200)}` : `I drafted a GOAL run: ${clipText(cfg.goal, 200)}`),
  );
  const lines = ['**Proposed setup**'];
  lines.push(`- Kind: ${live ? 'LIVE — learns from data with + / − rewards' : 'GOAL — build · test · score · learn'}`);
  lines.push(`- Project folder: ${cfg.workspace ? `\`${cfg.workspace}\`` : 'not chosen yet'}`);
  if (live) {
    const l = cfg.live!;
    lines.push(`- Data: ${feedLabel(l.feed)} · every ${secondsLabel(l.intervalSeconds)}`);
    const derivedAll = l.rewardRules.length > 0 && l.rewardRules.every((r) => r.source === 'derived');
    lines.push(
      `- Rewards: ${
        l.rewardRules.length
          ? `${l.rewardRules.map((r) => `${r.sign === '+' ? '+' : '−'} ${r.description}`).join('; ')}${derivedAll ? ' (worked out from the objective and the project — edit them freely)' : ''}`
          : `none given — I'll work them out from the objective${cfg.workspace ? ' and the project' : ' (and the project folder once it is chosen)'} when the run starts`
      }`,
    );
    lines.push(
      `- Policy: ${l.policyKind} · ${l.runtime === 'node' ? 'Node' : 'Python'} · ${l.actionMode === 'live' ? 'LIVE actions' : 'shadow mode (actions are only logged and scored)'}`,
    );
    const triggers = [
      l.learnEveryObservations !== null ? `every ${l.learnEveryObservations} observations` : '',
      l.learnEveryMinutes !== null ? `every ${formatNumber(l.learnEveryMinutes, 3)} minutes` : '',
    ].filter(Boolean);
    lines.push(`- Learning: ${triggers.length ? triggers.join(' or ') : 'only when you ask'} · promote at +${l.promoteMarginPct}%`);
    // §21.1: extra data the engine polls into every observation (context.<id>)
    if (l.dataSources?.some((s) => s.enabled !== false)) lines.push(`- Extra data: ${describeDataSourceList(l.dataSources)} — merged into every observation under context.<id>`);
    if (l.history?.length) lines.push(`- Old data: ${l.history.map((h) => `\`${clipText(h.path, 80)}\``).join(', ')} — measured for the starting point`);
  } else {
    lines.push(`- Checks: ${cfg.checks.map(checkSummary).join(', ') || 'none yet'}${input.suggested ? ' (suggested from the folder)' : ''}`);
    if (cfg.appStartCommand || cfg.appUrl) {
      lines.push(`- App: ${cfg.appStartCommand ? `\`${cfg.appStartCommand}\`` : 'no start command'}${cfg.appUrl ? ` at ${cfg.appUrl}` : ''}`);
    }
    lines.push(`- Up to ${cfg.maxIterations} iterations · target score ${cfg.targetScore} · patience ${cfg.patience}`);
  }
  if (cfg.environment?.length) {
    lines.push(
      `- Environment: ${environmentSummary(cfg.environment)}${input.environmentDetected ? ' (found in the project folder)' : ''} — started before the run and kept running while it is active`,
    );
  }
  lines.push(`- Builder model: ${cfg.builderModel || 'not chosen yet'}${cfg.judgeModel ? ` · judge: ${cfg.judgeModel}` : ''} · YOLO ${cfg.yolo ? 'on' : 'off'}`);
  lines.push(
    autopilotEnabled(cfg)
      ? '- Autopilot on: runs alone — retries failed cycles, self-heals the feed and environment, resumes after restarts; only STOP ends it'
      : '- Autopilot off: the run pauses after a restart and stops after repeated failures',
  );
  parts.push(lines.join('\n'));
  const needs = missingEssentials(cfg, input.missing);
  if (needs.length) parts.push(`**Before it can start:**\n${needs.map((n) => `- ${n}`).join('\n')}`);
  if (input.modelProblem) {
    parts.push(`_The coordinator model was not available (${clipText(input.modelProblem, 200)}), so this setup was derived from your text directly._`);
  }
  parts.push(
    needs.length
      ? 'Tell me what to change, or open SETTINGS to adjust anything.'
      : 'Press START when you are ready — or tell me what to change, or open SETTINGS to adjust anything.',
  );
  return parts.join('\n\n');
}

export interface DraftInput {
  text: string;
  /** '' when no folder was chosen yet */
  workspace: string;
  kind: ReinforceKind | null;
  settings: GlobalSettings;
  ollama: OllamaClient | null;
  /** '' → heuristic draft only */
  model: string;
  signal?: AbortSignal;
  /** check suggestions for a goal run with a folder (reinforce/suggest.ts) */
  suggest?(goal: string, signal?: AbortSignal): Promise<ReinforceSuggestion | null>;
}

export interface DraftResult {
  config: ReinforceConfig;
  title: string;
  reply: string;
  kindDetectedBy: 'user' | 'model' | 'text';
  /** §14.1: reward rules derived at draft time (a live draft without rules whose folder is known); the config carries them */
  derived: DerivedRewardRules | null;
}

function draftRawConfig(kind: ReinforceKind, text: string, workspace: string, settings: GlobalSettings, parsed: ParsedDraft | null): Record<string, unknown> {
  // Chat-first runs are meant to run alone (SPEC-PHASE3.md §13): YOLO + autopilot on, no time / version budget.
  const base = { kind, workspace, builderModel: settings.defaultCodeModel ?? '', yolo: true, autopilot: true, maxMinutes: null };
  if (kind === 'live') {
    const objective = clipText(parsed?.live.objective || parsed?.goal || text, REINFORCE_LIMITS.maxTextChars);
    const rules = parsed?.live.rewardRules.length ? parsed.live.rewardRules : parseRewardStatements(text);
    const live: Record<string, unknown> = {
      objective,
      feed: parsed ? draftFeed(parsed.live, text) : { kind: 'agent_built', description: clipText(text, REINFORCE_LIMITS.maxTextChars) },
      intervalSeconds: parsed?.live.intervalSeconds ?? parseIntervalSeconds(text) ?? LIVE_DEFAULTS.intervalSeconds,
      rewardRules: rules,
    };
    if (parsed?.live.rewardDelaySteps !== null && parsed?.live.rewardDelaySteps !== undefined) live.rewardDelaySteps = parsed.live.rewardDelaySteps;
    if (parsed?.live.policyKind) live.policyKind = parsed.live.policyKind;
    if (parsed?.live.runtime) live.runtime = parsed.live.runtime;
    // "keep learning code under rl/" → the policy versions live there (the model's field, else the text)
    const policyDir = parsed?.live.policyDir || parsePolicyDir(text);
    if (policyDir) live.policyDir = policyDir;
    // §21.1: a crypto / bitcoin / Polymarket run starts with the key-less crypto data sources (ticker, candles,
    // funding, open interest, Fear & Greed, a second spot price, news rated by the judge model)
    const feedDescription = parsed?.live.feedDescription || '';
    if (mentionsCrypto(`${text}\n${objective}\n${feedDescription}`)) {
      const suggested = suggestDataSources(`${objective}\n${text}`, feedDescription);
      if (suggested.length) live.dataSources = suggested;
    }
    return { ...base, goal: objective, checks: [], live };
  }
  const goal = clipText(parsed?.goal || text, REINFORCE_LIMITS.maxTextChars);
  return { ...base, goal, successCriteria: parsed?.successCriteria ?? '', checks: [defaultGoalCheck(goal)] };
}

/** Chat-first creation: description → complete draft config + title + the coordinator's explanation. */
export async function draftRun(input: DraftInput): Promise<DraftResult> {
  const text = input.text.trim();
  let parsed: ParsedDraft | null = null;
  let modelProblem: string | null = null;
  const model = input.model.trim();
  if (input.ollama && model) {
    const prompt = buildDraftPrompt({ text, workspace: input.workspace, kind: input.kind });
    try {
      parsed = await callModelJson({
        ollama: input.ollama,
        model,
        system: prompt.system,
        user: prompt.user,
        schema: DRAFT_SCHEMA as unknown as Record<string, unknown>,
        keepAlive: input.settings.keepAlive,
        numCtx: 16384,
        temperature: 0.2,
        signal: input.signal,
        validate: parseDraftReply,
      });
    } catch (err) {
      modelProblem = input.signal?.aborted ? 'it took too long' : errorMessage(err);
    }
  } else {
    modelProblem = 'no model is selected';
  }
  const kind: ReinforceKind = input.kind ?? parsed?.kind ?? detectRunKind(text);
  const kindDetectedBy: DraftResult['kindDetectedBy'] = input.kind ? 'user' : parsed?.kind ? 'model' : 'text';
  let config: ReinforceConfig;
  try {
    config = normalizeReinforceConfig(draftRawConfig(kind, text, input.workspace, input.settings, parsed), input.settings, null, { allowEmptyWorkspace: true });
  } catch {
    config = normalizeReinforceConfig(draftRawConfig(kind, text, input.workspace, input.settings, null), input.settings, null, { allowEmptyWorkspace: true });
  }
  let suggested = false;
  if (kindOf(config) === 'goal' && config.workspace && input.suggest) {
    const suggestion = await input.suggest(config.goal, input.signal).catch(() => null);
    if (suggestion?.checks.length) {
      config = {
        ...config,
        checks: suggestion.checks,
        appStartCommand: suggestion.appStartCommand,
        appUrl: suggestion.appUrl,
        appReadyPattern: suggestion.appReadyPattern,
        successCriteria: config.successCriteria || suggestion.successCriteria,
      };
      suggested = true;
    }
  }
  let environmentDetected = false;
  if (config.workspace && !config.environment?.length) {
    const detected = await detectEnvironment(config.workspace).catch(() => [] as EnvironmentProcessSpec[]);
    // A goal run's app start command is already started for its checks — don't start a second copy.
    const usable = detected.filter((p) => !(kindOf(config) === 'goal' && config.appStartCommand && p.command === config.appStartCommand));
    if (usable.length) {
      config = { ...config, environment: usable };
      environmentDetected = true;
    }
  }
  // §14.1: a live draft without + / − statements works its rules out from the objective and the folder right away
  let derived: DerivedRewardRules | null = null;
  if (kindOf(config) === 'live' && config.live && !config.live.rewardRules.length && config.workspace) {
    try {
      derived = await deriveRewardRules({
        objective: config.live.objective,
        userText: text,
        workspace: config.workspace,
        ollama: input.ollama,
        model,
        signal: input.signal,
        keepAlive: input.settings.keepAlive,
      });
      config = { ...config, live: { ...config.live, rewardRules: derived.rules } };
    } catch {
      derived = null; // aborted / timed out: the engine derives at setup start instead
    }
  }
  const titleSource = parsed?.title.trim() || titleFromText(text);
  const title = titleSource.length > 60 ? `${titleSource.slice(0, 59).trimEnd()}…` : titleSource;
  const reply = composeDraftReply({ config, modelReply: parsed?.reply ?? '', missing: parsed?.missing ?? [], suggested, modelProblem, environmentDetected, derived });
  return { config, title, reply, kindDetectedBy, derived };
}
