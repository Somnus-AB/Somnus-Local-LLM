// Somnus AI DevTool — LIVE reinforcement harness for Node policies (SPEC-PHASE3.md §9.1).
//
// Policy (policy.mjs in a version folder):
//   export function createPolicy(stateDir) { return { act(observation), learn?(observation, action, reward), save?() } }
//   (act/learn/save may return promises; `export default` of the factory and `export class Policy` work as well)
//   process.env.LOCALCLAUDE_ACTION_MODE is "shadow" or "live" — side effects are only allowed in "live".
//   In "live" the policy executes its decision itself (e.g. through the environment's HTTP API) and tags every
//   executed action with process.env.LOCALCLAUDE_SOURCE_TAG (e.g. "rl-v3"), the tag of its version.
//   In "shadow" (dry runs, replays, reward tests, challenger runners) a policy returns its decision with
//   traded: true WITHOUT executing it. Orders are blocked outside live mode: before the policy / reward module is
//   imported the harness installs an order guard — globalThis.fetch and http.request / https.request reject every
//   method but GET / HEAD / OPTIONS with an OrderBlocked error and count the attempt instead of sending it (requests to
//   the Ollama server named by LOCALCLAUDE_OLLAMA_URL stay allowed so LLM policies can still decide). The dry run
//   counts an act() whose order was blocked as a trade intent.
//   Decision explanation (SPEC-PHASE3.md §12.1): the action object act() returns may carry three optional keys that
//   the harness lifts into the "action" message (the action itself is passed on unchanged, so learn() and the reward
//   function see exactly what act() returned):
//     { action: 'HOLD',
//       reasoning: 'Down edge 1.1% is below the 3% threshold — holding',   // one plain sentence
//       signals: { edge_pct: 1.1, threshold_pct: 3, momentum: 'down' },    // flat: numbers, strings, booleans
//       traded: false }                                                    // true only when this decision is a trade
//
// Reward function (reward.mjs):
//   export const REWARD_DELAY_STEPS = 1;   // optional: steps until an action's outcome is known (SPEC §13.1.6)
//   export function reward(history, t) { return { breakdown: { ruleId: magnitude } } }
//   history[i] = { seq, observation, action }; history[t] is the scored step; the history ends `delay` steps after it
//   and holds up to HISTORY_BEFORE earlier steps. Magnitude: 0 = rule did not apply, 1 = fully (larger values such as
//   amounts are fine); null = decided by the judge (hybrid mode). The harness applies signs and weights:
//   "+" rule → weight × magnitude, "-" rule → −weight × |magnitude|; total = sum.
//   REWARD_DELAY_STEPS (an integer 1–5000) is reported in the rewarder's ready message and used by the tools when
//   --delay is not given.
//   export function objective_metric(history, t) { return <number|null> }   // optional (SPEC §14.1): the objective's
//   own metric for the scored step (equity delta, trade PnL …), independent of the rules — the replay reports its mean
//   so the run can audit whether the reward still measures the objective.
//
// Tunables (SPEC §14.2): params.json next to policy.mjs (or the file named by LOCALCLAUDE_PARAMS_PATH) is read when
//   the policy loads — passed as createPolicy(stateDir, params) / new Policy(stateDir, params) and set as
//   policy.params — and re-read every LOCALCLAUDE_PARAMS_REFRESH_SECONDS (default 10) while the runner is alive: a
//   changed file updates policy.params and calls onParams(params) when the policy defines it.

import fs from 'node:fs';
import http from 'node:http';
import https from 'node:https';
import { syncBuiltinESMExports } from 'node:module';
import path from 'node:path';
import readline from 'node:readline';
import { format } from 'node:util';
import { pathToFileURL } from 'node:url';

export const HISTORY_BEFORE = 64;
export const REWARD_DELAY_MIN = 1;
export const REWARD_DELAY_MAX = 5000;
export const PARAMS_FILE = 'params.json';
export const DEFAULT_PARAMS_REFRESH_SECONDS = 10;
const MAX_SIGNALS = 40;
const MAX_REASONING_CHARS = 500;
const MAX_SIGNAL_TEXT_CHARS = 200;

// ───────────────────────────── stdio ─────────────────────────────

/** Routes console output of user code to stderr; returns an emitter writing protocol lines to stdout. */
export function setupStdio() {
  const toStderr = (...args) => {
    try {
      process.stderr.write(`${format(...args)}\n`);
    } catch {
      /* ignore */
    }
  };
  console.log = toStderr;
  console.info = toStderr;
  console.debug = toStderr;
  console.warn = toStderr;
  console.trace = toStderr;
  return {
    emit(obj) {
      process.stdout.write(`${JSON.stringify(jsonable(obj))}\n`);
    },
  };
}

/** Exits once everything written to stdout has been flushed (pipes are asynchronous on Windows). */
export function exitWhenFlushed(code) {
  process.stdout.write('', () => process.exit(code));
}

/** Async iterator of { msg, problem } for each non-empty stdin line. */
export async function* readMessages() {
  const rl = readline.createInterface({ input: process.stdin, crlfDelay: Infinity, terminal: false });
  for await (const raw of rl) {
    const line = raw.trim();
    if (!line) continue;
    let msg;
    try {
      msg = JSON.parse(line);
    } catch (err) {
      yield { msg: null, problem: `invalid JSON message: ${err.message}` };
      continue;
    }
    if (!msg || typeof msg !== 'object' || Array.isArray(msg)) {
      yield { msg: null, problem: 'a message must be a JSON object' };
      continue;
    }
    yield { msg, problem: null };
  }
}

// ───────────────────────────── JSON safety ─────────────────────────────

export function jsonable(value, depth = 0, seen = new WeakSet()) {
  if (depth > 64) return null;
  if (value === null || value === undefined) return null;
  const t = typeof value;
  if (t === 'number') return Number.isFinite(value) ? value : null;
  if (t === 'string' || t === 'boolean') return value;
  if (t === 'bigint') return value.toString();
  if (t === 'function' || t === 'symbol') return null;
  if (value instanceof Date) return value.toISOString();
  if (ArrayBuffer.isView(value)) return Array.from(value, (v) => jsonable(v, depth + 1, seen));
  if (t === 'object') {
    if (seen.has(value)) return null;
    seen.add(value);
    try {
      if (Array.isArray(value) || value instanceof Set) return Array.from(value, (v) => jsonable(v, depth + 1, seen));
      if (value instanceof Map) {
        const out = {};
        for (const [k, v] of value) out[String(k)] = jsonable(v, depth + 1, seen);
        return out;
      }
      if (typeof value.toJSON === 'function') return jsonable(value.toJSON(), depth + 1, seen);
      const out = {};
      for (const [k, v] of Object.entries(value)) {
        if (v === undefined || typeof v === 'function') continue;
        out[k] = jsonable(v, depth + 1, seen);
      }
      return out;
    } finally {
      seen.delete(value);
    }
  }
  return String(value);
}

export function shortError(err, limit = 1800) {
  let text = err && typeof err === 'object' && typeof err.stack === 'string' ? err.stack : String(err);
  if (err && typeof err === 'object' && err.message && !text.includes(err.message)) text = `${err.message}\n${text}`;
  const lines = text.split(/\r?\n/).slice(0, 10).join('\n');
  return lines.length <= limit ? lines : `${lines.slice(0, limit - 1)}…`;
}

// ───────────────────────────── args ─────────────────────────────

/** `--key value` / `--flag` parser. */
export function parseArgs(argv, flags = []) {
  const out = {};
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (!a.startsWith('--')) continue;
    const key = a.slice(2);
    if (flags.includes(key)) {
      out[key] = true;
      continue;
    }
    const eq = key.indexOf('=');
    if (eq >= 0) {
      out[key.slice(0, eq)] = key.slice(eq + 1);
      continue;
    }
    out[key] = argv[i + 1];
    i++;
  }
  return out;
}

export function intArg(value, fallback) {
  if (value === undefined || value === null || value === '') return fallback;
  const n = Number(value);
  return Number.isInteger(n) ? n : fallback;
}

// ───────────────────────────── order guard (everything but live mode) ─────────────────────────────

const SAFE_HTTP_METHODS = new Set(['GET', 'HEAD', 'OPTIONS']);
export const ORDER_GUARD_MARKER = 'LocalClaude dry run';
const ORDER_BLOCKED_CODE = 'LOCALCLAUDE_ORDER_BLOCKED';
const GUARD_MARK = Symbol.for('localclaude.orderGuard');
const MAX_BLOCKED_RECORDED = 200;
const MAX_BLOCKED_LOGGED = 3;
const LOOPBACK_HOSTS = new Set(['localhost', '127.0.0.1', '::1']);

/** The most recent blocked attempts ({ method, url }, at most MAX_BLOCKED_RECORDED). */
const blockedAttempts = [];
let blockedTotal = 0;
let guardInstalled = false;
/** "host:port" of the Ollama server LLM policies call — the one exemption (null when none). */
let guardExempt = null;

/** A state-changing HTTP request (anything but GET / HEAD / OPTIONS) made outside live mode. */
export class OrderBlockedError extends Error {
  constructor(method, url) {
    super(
      `${ORDER_GUARD_MARKER}: ${method} ${url} was blocked — orders are only sent in live mode (LOCALCLAUDE_ACTION_MODE=live). Return the decision with "traded": true instead of executing it.`,
    );
    this.name = 'OrderBlocked';
    this.code = ORDER_BLOCKED_CODE;
    this.method = method;
    this.url = url;
  }
}

function hostKey(host) {
  const text = String(host ?? '').trim().toLowerCase().replace(/^\[|\]$/g, '');
  return LOOPBACK_HOSTS.has(text) ? 'loopback' : text;
}

function defaultPort(protocol) {
  return protocol === 'https:' ? 443 : 80;
}

/** "host:port" of an absolute URL, or null. */
function urlTarget(url) {
  try {
    const u = new URL(String(url));
    if (!u.hostname) return null;
    return `${hostKey(u.hostname)}:${u.port ? Number(u.port) : defaultPort(u.protocol)}`;
  } catch {
    return null;
  }
}

function exemptTarget() {
  const ollama = urlTarget((process.env.LOCALCLAUDE_OLLAMA_URL ?? '').trim());
  if (!ollama || ollama === urlTarget((process.env.LOCALCLAUDE_ENV_URL ?? '').trim())) return null;
  return ollama;
}

function recordBlocked(method, url) {
  blockedTotal++;
  blockedAttempts.push({ method, url });
  if (blockedAttempts.length > MAX_BLOCKED_RECORDED) blockedAttempts.shift();
  if (blockedTotal <= MAX_BLOCKED_LOGGED) {
    try {
      process.stderr.write(`order guard: blocked ${method} ${url} (LOCALCLAUDE_ACTION_MODE is not live)\n`);
    } catch {
      /* ignore */
    }
  }
}

/** { method, url, target } of an http.request / https.request call (url and/or options). */
function describeNodeRequest(args, fallbackProtocol) {
  let target = null;
  let options = {};
  if (typeof args[0] === 'string' || args[0] instanceof URL) {
    try {
      target = new URL(String(args[0]));
    } catch {
      target = null;
    }
    if (args[1] && typeof args[1] === 'object') options = args[1];
  } else if (args[0] && typeof args[0] === 'object') options = args[0];
  const method = String(options.method || 'GET').toUpperCase();
  const protocol = options.protocol || (target ? target.protocol : fallbackProtocol);
  if (options.socketPath) return { method, url: `${protocol}//unix:${options.socketPath}:${options.path || '/'}`, target: null };
  const hostname = String(options.hostname || options.host || (target ? target.hostname : '') || 'localhost').replace(/^\[|\]$/g, '');
  const port = Number(options.port || (target && target.port) || options.defaultPort || defaultPort(protocol));
  const pathPart = options.path || (target ? `${target.pathname}${target.search}` : '/');
  const shownHost = hostname.includes(':') ? `[${hostname}]` : hostname;
  const url = `${protocol}//${shownHost}${port === defaultPort(protocol) ? '' : `:${port}`}${pathPart}`;
  return { method, url, target: `${hostKey(hostname)}:${port}` };
}

/** { method, url } of a fetch(input, init) call. */
function describeFetch(input, init) {
  const isRequest = typeof Request !== 'undefined' && input instanceof Request;
  const fromInput = isRequest || (input && typeof input === 'object' && typeof input.method === 'string') ? input.method : 'GET';
  const method = String(init && init.method != null ? init.method : fromInput).toUpperCase();
  let url;
  if (typeof input === 'string') url = input;
  else if (input instanceof URL) url = input.href;
  else if (input && typeof input === 'object' && typeof input.url === 'string') url = input.url;
  else url = String(input);
  return { method, url };
}

function wrapNodeRequest(mod, protocol) {
  const original = mod.request;
  if (typeof original !== 'function' || original[GUARD_MARK]) return;
  const guarded = function request(...args) {
    const { method, url, target } = describeNodeRequest(args, protocol);
    if (!SAFE_HTTP_METHODS.has(method) && (guardExempt === null || target !== guardExempt)) {
      recordBlocked(method, url);
      throw new OrderBlockedError(method, url);
    }
    return original.apply(this, args);
  };
  guarded[GUARD_MARK] = true;
  mod.request = guarded;
}

/**
 * Blocks every HTTP request but GET / HEAD / OPTIONS unless LOCALCLAUDE_ACTION_MODE is exactly "live": wraps
 * globalThis.fetch (rejects with OrderBlockedError) and http.request / https.request (throw), then syncs the named
 * ESM exports of node:http / node:https so `import { request } from 'node:http'` sees the guard too. Every attempt is
 * recorded (blockedOrderCount()). The mode is read once, here. Idempotent. Returns true when the guard is active.
 */
export function installOrderGuard() {
  if (process.env.LOCALCLAUDE_ACTION_MODE === 'live') return false;
  if (guardInstalled) return true;
  guardInstalled = true;
  guardExempt = exemptTarget();
  const originalFetch = globalThis.fetch;
  if (typeof originalFetch === 'function' && !originalFetch[GUARD_MARK]) {
    const guardedFetch = function fetch(input, init) {
      let described;
      try {
        described = describeFetch(input, init);
      } catch {
        described = { method: 'GET', url: '' };
      }
      if (!SAFE_HTTP_METHODS.has(described.method) && (guardExempt === null || urlTarget(described.url) !== guardExempt)) {
        recordBlocked(described.method, described.url);
        return Promise.reject(new OrderBlockedError(described.method, described.url));
      }
      return originalFetch.call(this, input, init);
    };
    guardedFetch[GUARD_MARK] = true;
    globalThis.fetch = guardedFetch;
  }
  wrapNodeRequest(http, 'http:');
  wrapNodeRequest(https, 'https:');
  syncBuiltinESMExports();
  // a fire-and-forget order (fetch without catch) must not crash the harness: its rejection is the guard's doing
  process.on('unhandledRejection', (reason) => {
    if (isOrderBlocked(reason)) return;
    throw reason;
  });
  return true;
}

// ───────────────────────────── order cap (live mode only, SPEC-PHASE3.md §18.3) ─────────────────────────────

export const ORDER_CAP_MARKER = 'LocalClaude order limit';
const CAP_MARK = Symbol.for('localclaude.orderCap');
let capInstalled = false;
const capTimes = [];
let capBlockedTotal = 0;

export class OrderCapReachedError extends Error {
  constructor(method, url, cap, windowSeconds) {
    super(
      `${ORDER_CAP_MARKER}: ${method} ${url} was blocked — already ${cap} orders in the last ${windowSeconds} s, far more than the mission allows per round. Hold until the round is over and keep a record of the round you entered.`,
    );
    this.name = 'OrderCapReachedError';
    this.method = method;
    this.url = url;
  }
}

/** How many live orders the order cap has blocked in this process. */
export function orderCapBlockedCount() {
  return capBlockedTotal;
}

/**
 * Live mode only: blocks orders to the environment above LOCALCLAUDE_ORDER_CAP within any
 * LOCALCLAUDE_ORDER_CAP_WINDOW_SECONDS window — a safety net; the policy itself keeps the mission's limit. Only requests
 * to LOCALCLAUDE_ENV_URL's host count (without it: every host but the Ollama server). Read once, idempotent. Returns
 * true when the cap is active.
 */
export function installOrderCap() {
  if (process.env.LOCALCLAUDE_ACTION_MODE !== 'live') return false;
  const cap = Number.parseInt(process.env.LOCALCLAUDE_ORDER_CAP ?? '', 10);
  const windowSeconds = Number(process.env.LOCALCLAUDE_ORDER_CAP_WINDOW_SECONDS ?? '');
  if (!(cap >= 1) || !(windowSeconds > 0)) return false;
  if (capInstalled) return true;
  capInstalled = true;
  const envTarget = urlTarget((process.env.LOCALCLAUDE_ENV_URL ?? '').trim());
  const exempt = exemptTarget();
  const counted = (target) => (envTarget !== null ? target === envTarget : exempt === null || target !== exempt);
  const admit = (method, url, target) => {
    if (SAFE_HTTP_METHODS.has(method) || !counted(target)) return null;
    const now = Date.now();
    while (capTimes.length && now - capTimes[0] > windowSeconds * 1000) capTimes.shift();
    if (capTimes.length >= cap) {
      capBlockedTotal++;
      if (capBlockedTotal <= MAX_BLOCKED_LOGGED) {
        try {
          process.stderr.write(`order cap: blocked ${method} ${url} (${cap} orders within ${windowSeconds} s already)\n`);
        } catch {
          /* ignore */
        }
      }
      return new OrderCapReachedError(method, url, cap, windowSeconds);
    }
    capTimes.push(now);
    return null;
  };
  const originalFetch = globalThis.fetch;
  if (typeof originalFetch === 'function' && !originalFetch[CAP_MARK]) {
    const cappedFetch = function fetch(input, init) {
      let described;
      try {
        described = describeFetch(input, init);
      } catch {
        described = { method: 'GET', url: '' };
      }
      const err = admit(described.method, described.url, urlTarget(described.url));
      if (err) return Promise.reject(err);
      return originalFetch.call(this, input, init);
    };
    cappedFetch[CAP_MARK] = true;
    globalThis.fetch = cappedFetch;
  }
  for (const [mod, protocol] of [
    [http, 'http:'],
    [https, 'https:'],
  ]) {
    const original = mod.request;
    if (typeof original !== 'function' || original[CAP_MARK]) continue;
    const capped = function request(...args) {
      const { method, url, target } = describeNodeRequest(args, protocol);
      const err = admit(method, url, target);
      if (err) throw err;
      return original.apply(this, args);
    };
    capped[CAP_MARK] = true;
    mod.request = capped;
  }
  syncBuiltinESMExports();
  return true;
}

/** How many requests the order guard has blocked in this process. */
export function blockedOrderCount() {
  return blockedTotal;
}

/** The most recent blocked attempts as { method, url }. */
export function blockedOrders() {
  return blockedAttempts.map((a) => ({ ...a }));
}

/** True when `err` is — or wraps (cause / errors / reason) — an OrderBlockedError. */
export function isOrderBlocked(err) {
  const stack = [err];
  const seen = new Set();
  while (stack.length && seen.size < 32) {
    const item = stack.pop();
    if (!item || typeof item !== 'object' || seen.has(item)) continue;
    seen.add(item);
    if (item instanceof OrderBlockedError || item.code === ORDER_BLOCKED_CODE) return true;
    if (typeof item.message === 'string' && item.message.includes(ORDER_GUARD_MARKER) && item.message.includes('was blocked')) return true;
    stack.push(item.cause, item.reason);
    if (Array.isArray(item.errors)) stack.push(...item.errors);
  }
  return false;
}

// ───────────────────────────── loading user code ─────────────────────────────

async function importFile(file) {
  const abs = path.resolve(file);
  if (!fs.existsSync(abs)) throw new Error(`${abs} does not exist`);
  return import(pathToFileURL(abs).href);
}

/** The tunables file of a policy version: LOCALCLAUDE_PARAMS_PATH or <policyDir>/params.json (SPEC §14.2). */
export function paramsPathFor(policyDir) {
  const configured = (process.env.LOCALCLAUDE_PARAMS_PATH ?? '').trim();
  return configured || path.join(policyDir, PARAMS_FILE);
}

export function paramsRefreshSeconds() {
  const raw = (process.env.LOCALCLAUDE_PARAMS_REFRESH_SECONDS ?? '').trim();
  const n = raw ? Number(raw) : DEFAULT_PARAMS_REFRESH_SECONDS;
  return Number.isFinite(n) && n >= 0 ? n : DEFAULT_PARAMS_REFRESH_SECONDS;
}

/** { params, mtime } of a params.json (params null when missing, unreadable or not an object). */
export function loadParams(file) {
  if (!file) return { params: null, mtime: null };
  try {
    const mtime = fs.statSync(file).mtimeMs;
    const data = JSON.parse(fs.readFileSync(file, 'utf8').replace(/^﻿/, ''));
    return { params: data && typeof data === 'object' && !Array.isArray(data) ? data : null, mtime };
  } catch {
    return { params: null, mtime: null };
  }
}

function exposeParams(obj, params) {
  try {
    obj.params = params;
  } catch {
    /* a frozen policy object keeps its own params */
  }
}

export async function loadPolicy(policyDir, stateDir) {
  const entry = path.join(policyDir, 'policy.mjs');
  if (!fs.existsSync(entry)) throw new Error(`policy.mjs not found in ${path.resolve(policyDir)}`);
  fs.mkdirSync(stateDir, { recursive: true });
  const paramsPath = paramsPathFor(policyDir);
  const loaded = loadParams(paramsPath);
  let paramsMtime = loaded.mtime;
  installOrderGuard(); // before the policy module is imported: no orders outside live mode
  installOrderCap(); // live mode: orders above the mission's cap per round length are blocked (SPEC-PHASE3.md §18.3)
  const mod = await importFile(entry);
  let obj = null;
  if (typeof mod.createPolicy === 'function') obj = await mod.createPolicy(stateDir, loaded.params);
  else if (typeof mod.Policy === 'function') obj = new mod.Policy(stateDir, loaded.params);
  else if (typeof mod.default === 'function') {
    try {
      obj = await mod.default(stateDir, loaded.params);
    } catch (err) {
      if (err instanceof TypeError && /class constructor/i.test(err.message)) obj = new mod.default(stateDir, loaded.params);
      else throw err;
    }
  } else if (typeof mod.act === 'function') obj = mod;
  if (!obj || typeof obj.act !== 'function') {
    throw new Error('policy.mjs must export createPolicy(stateDir) returning { act(observation), learn?, save? }');
  }
  if (obj && typeof obj === 'object') exposeParams(obj, loaded.params);
  let lastChecked = Date.now();
  const wrapper = {
    canLearn: typeof obj.learn === 'function',
    params: loaded.params,
    paramsPath,
    async act(observation) {
      return jsonable(await obj.act(observation));
    },
    async learn(observation, action, reward) {
      if (typeof obj.learn === 'function') await obj.learn(observation, action, reward);
    },
    async save() {
      if (typeof obj.save === 'function') await obj.save();
    },
    /** A (re)loaded params.json: updates policy.params and calls onParams(params) when defined. */
    async applyParams(params) {
      wrapper.params = params;
      if (obj && typeof obj === 'object') exposeParams(obj, params);
      if (typeof obj.onParams === 'function') await obj.onParams(params);
      else if (typeof obj.on_params === 'function') await obj.on_params(params);
    },
    /** Re-reads params.json when it changed (checked at most every `minIntervalMs`). True when applied. */
    async refreshParams(minIntervalMs = paramsRefreshSeconds() * 1000) {
      const now = Date.now();
      if (now - lastChecked < minIntervalMs) return false;
      lastChecked = now;
      let mtime = null;
      try {
        mtime = fs.statSync(paramsPath).mtimeMs;
      } catch {
        mtime = null;
      }
      if (mtime === paramsMtime) return false;
      const next = loadParams(paramsPath);
      paramsMtime = next.mtime ?? mtime;
      await wrapper.applyParams(next.params);
      return true;
    },
  };
  return wrapper;
}

/**
 * { reward, delay, objectiveMetric } of a reward module (delay = its REWARD_DELAY_STEPS, null when not declared;
 * objectiveMetric = its optional objective_metric / objectiveMetric function, SPEC §14.1); null without a file.
 */
export async function loadRewardModule(file) {
  installOrderGuard(); // before the reward module (and the reward tests) are imported
  if (!file) return null;
  const mod = await importFile(file);
  const fn = typeof mod.reward === 'function' ? mod.reward : typeof mod.default === 'function' ? mod.default : null;
  if (!fn) throw new Error('the reward file must export function reward(history, t)');
  const objectiveMetric = typeof mod.objective_metric === 'function' ? mod.objective_metric : typeof mod.objectiveMetric === 'function' ? mod.objectiveMetric : null;
  return { reward: fn, delay: declaredRewardDelay(mod), objectiveMetric };
}

/** The objective metric of history[t] as a finite number, or null (no function, non-numeric or failing). */
export async function callObjectiveMetric(fn, history, t) {
  if (typeof fn !== 'function') return null;
  try {
    const value = await fn(history, t);
    if (value === null || value === undefined || typeof value === 'boolean') return null;
    const n = Number(value);
    return Number.isFinite(n) ? n : null;
  } catch {
    return null;
  }
}

export async function loadReward(file) {
  const loaded = await loadRewardModule(file);
  return loaded ? loaded.reward : null;
}

/** `export const REWARD_DELAY_STEPS` of a reward module as an integer within 1–5000 (clamped), else null. */
export function declaredRewardDelay(mod) {
  if (!mod || typeof mod !== 'object') return null;
  const value = mod.REWARD_DELAY_STEPS ?? (mod.default && typeof mod.default === 'object' ? mod.default.REWARD_DELAY_STEPS : undefined);
  if (value === undefined || value === null || typeof value === 'boolean') return null;
  const n = Number(value);
  if (!Number.isFinite(n)) return null;
  return Math.min(REWARD_DELAY_MAX, Math.max(REWARD_DELAY_MIN, Math.round(n)));
}

/** The reward delay a tool uses: the explicit --delay when given, else the module's declaration, else `fallback`. */
export function effectiveDelay(arg, loaded, fallback = 1) {
  if (arg !== undefined && arg !== null && String(arg).trim() !== '' && String(arg).trim().toLowerCase() !== 'auto') {
    const n = Number(arg);
    if (Number.isInteger(n)) return Math.max(0, n);
  }
  const declared = loaded && typeof loaded === 'object' ? loaded.delay : null;
  return typeof declared === 'number' ? declared : Math.max(0, fallback);
}

// ───────────────────────────── decision explanation (§12.1) ─────────────────────────────

function signalValue(value) {
  if (typeof value === 'boolean') return value;
  if (typeof value === 'number') return Number.isFinite(value) ? value : null;
  if (typeof value === 'bigint') return Number(value);
  if (typeof value === 'string') {
    const text = value.trim();
    if (!text) return null;
    return text.length <= MAX_SIGNAL_TEXT_CHARS ? text : `${text.slice(0, MAX_SIGNAL_TEXT_CHARS - 1)}…`;
  }
  return null;
}

/** { reasoning, signals, traded } lifted out of an action object (already JSON-safe); defaults otherwise. */
export function decisionFields(action) {
  const out = { reasoning: null, signals: null, traded: false };
  if (!action || typeof action !== 'object' || Array.isArray(action)) return out;
  if (typeof action.reasoning === 'string') {
    const text = action.reasoning.replace(/\s+/g, ' ').trim();
    if (text) out.reasoning = text.length <= MAX_REASONING_CHARS ? text : `${text.slice(0, MAX_REASONING_CHARS - 1)}…`;
  }
  if (action.signals && typeof action.signals === 'object' && !Array.isArray(action.signals)) {
    const flat = {};
    let count = 0;
    for (const [key, value] of Object.entries(action.signals)) {
      const shown = signalValue(value);
      if (shown === null) continue;
      flat[key] = shown;
      if (++count >= MAX_SIGNALS) break;
    }
    if (count) out.signals = flat;
  }
  const traded = action.traded;
  if (typeof traded === 'boolean') out.traded = traded;
  else if (typeof traded === 'number') out.traded = traded !== 0;
  else if (typeof traded === 'string') out.traded = ['true', 'yes', '1'].includes(traded.trim().toLowerCase());
  return out;
}

// ───────────────────────────── rules & rewards ─────────────────────────────

export function normalizeSign(sign) {
  const s = String(sign ?? '+').trim();
  return s === '-' || s === '−' || s === 'minus' || s === 'negative' ? '-' : '+';
}

function rulesFrom(data) {
  let list = data;
  if (list && typeof list === 'object' && !Array.isArray(list)) list = list.rewardRules ?? list.rules ?? [];
  if (!Array.isArray(list)) return [];
  return list
    .filter((r) => r && typeof r === 'object' && r.id !== undefined && r.id !== null)
    .map((r) => {
      const w = Number(r.weight ?? 1);
      return { id: String(r.id), sign: normalizeSign(r.sign), weight: Number.isFinite(w) ? w : 1 };
    });
}

export function parseRules(rulesFile, weightsJson) {
  let rules = [];
  if (rulesFile) rules = rulesFrom(JSON.parse(fs.readFileSync(rulesFile, 'utf8').replace(/^﻿/, '')));
  if (weightsJson) {
    const data = JSON.parse(weightsJson);
    if (data && typeof data === 'object' && !Array.isArray(data) && !('rewardRules' in data) && !('rules' in data)) {
      for (const [id, w] of Object.entries(data)) {
        const existing = rules.find((r) => r.id === id);
        if (existing) existing.weight = Number(w);
        else rules.push({ id, sign: '+', weight: Number(w) });
      }
    } else {
      rules = rulesFrom(data);
    }
  }
  return rules;
}

function asNumber(value) {
  if (value === null || value === undefined) return null;
  if (typeof value === 'boolean') return value ? 1 : 0;
  if (typeof value === 'number') return Number.isFinite(value) ? value : null;
  throw new Error(`rule values must be numbers, got ${typeof value}`);
}

export async function callReward(fn, history, t) {
  const result = await fn(history, t);
  let source;
  if (result && typeof result === 'object' && result.breakdown && typeof result.breakdown === 'object') source = result.breakdown;
  else if (result && typeof result === 'object' && !Array.isArray(result)) {
    source = { ...result };
    delete source.total;
  } else throw new Error('reward() must return { breakdown: { ruleId: magnitude } }');
  const raw = {};
  for (const [k, v] of Object.entries(source)) raw[k] = asNumber(v);
  return raw;
}

/** Rounds to 6 decimals and normalises -0 to 0. */
const round6 = (n) => Math.round(n * 1e6) / 1e6 + 0;

/** → { total, breakdown, missing } */
export function applyRules(raw, rules, missing = 'zero') {
  const breakdown = {};
  const missingIds = [];
  let total = 0;
  let counted = 0;
  for (const rule of rules) {
    if (!Object.prototype.hasOwnProperty.call(raw, rule.id)) missingIds.push(rule.id);
    const value = raw[rule.id];
    if (value === null || value === undefined) {
      if (missing === 'zero') {
        breakdown[rule.id] = 0;
        counted++;
      } else breakdown[rule.id] = null;
      continue;
    }
    const w = Number(rule.weight ?? 1);
    const signed = round6(rule.sign === '-' ? -w * Math.abs(value) : w * value);
    breakdown[rule.id] = signed;
    total += signed;
    counted++;
  }
  return { total: rules.length && counted ? round6(total) : null, breakdown, missing: missingIds };
}

export function historyWindow(entries, index, delay) {
  const start = Math.max(0, index - HISTORY_BEFORE);
  const window = entries
    .slice(start, index + delay + 1)
    .map((e) => ({ seq: e.seq, observation: e.observation, action: e.action ?? null }));
  return { history: window, t: index - start };
}

// ───────────────────────────── data files ─────────────────────────────

function convertCell(text) {
  const v = text.trim();
  if (v === '') return null;
  if (/^(true|false)$/i.test(v)) return v.toLowerCase() === 'true';
  const n = Number(v);
  return Number.isFinite(n) ? n : v;
}

/** Minimal RFC 4180 CSV line parser (quotes, escaped quotes). */
export function parseCsvLine(line) {
  const out = [];
  let cur = '';
  let quoted = false;
  for (let i = 0; i < line.length; i++) {
    const ch = line[i];
    if (quoted) {
      if (ch === '"' && line[i + 1] === '"') {
        cur += '"';
        i++;
      } else if (ch === '"') quoted = false;
      else cur += ch;
    } else if (ch === '"') quoted = true;
    else if (ch === ',') {
      out.push(cur);
      cur = '';
    } else cur += ch;
  }
  out.push(cur);
  return out;
}

/** [{ seq, observation }] sorted by seq; unparseable lines are skipped. */
export function readRows(file, fmt) {
  if (!file || !fs.existsSync(file)) return [];
  const format = fmt || (file.toLowerCase().endsWith('.csv') ? 'csv' : 'jsonl');
  const text = fs.readFileSync(file, 'utf8').replace(/^﻿/, '');
  const lines = text.split(/\r?\n/);
  const rows = [];
  if (format === 'csv') {
    const header = lines.length ? parseCsvLine(lines[0]).map((h) => h.trim()) : [];
    let seq = 0;
    for (const line of lines.slice(1)) {
      if (!line.trim()) continue;
      const cells = parseCsvLine(line);
      const obs = {};
      header.forEach((h, i) => {
        if (h) obs[h] = convertCell(cells[i] ?? '');
      });
      rows.push({ seq: ++seq, observation: obs });
    }
    return rows;
  }
  let index = 0;
  for (const line of lines) {
    const t = line.trim();
    if (!t) continue;
    let rec;
    try {
      rec = JSON.parse(t);
    } catch {
      continue;
    }
    index++;
    if (rec && typeof rec === 'object' && !Array.isArray(rec) && 'observation' in rec && Number.isInteger(rec.seq)) {
      rows.push({ seq: rec.seq, observation: rec.observation });
    } else rows.push({ seq: index, observation: rec });
  }
  rows.sort((a, b) => a.seq - b.seq);
  return rows;
}
