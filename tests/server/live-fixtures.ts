import fs from 'node:fs';
import path from 'node:path';
import type { EnvironmentProcessSpec, EnvironmentProcessState, ReinforceRun } from '../../src/shared/reinforce';
import type { CodeChangeReport, EnvironmentManager, RebuildOptions, RebuildReport } from '../../src/server/reinforce/environment';
import type { LiveRuntime } from '../../src/server/reinforce/live/paths';

/** The environment server of the user's paper-trading desk, as a managed environment spec. */
export const DESK_SPEC: EnvironmentProcessSpec = {
  id: 'desk',
  name: 'Desk',
  command: 'npm start',
  cwd: null,
  readyUrl: 'http://127.0.0.1:8787/api',
  readyPattern: null,
  readyTimeoutSeconds: 60,
  restartOnExit: true,
  keepRunningWhenPaused: true,
};

/** Records how an engine drives the environment; `failures` ensures report the desk as failed first. */
export class FakeEnvironment implements EnvironmentManager {
  readonly log: string[] = [];
  failures = 0;
  onEnsure: ((run: ReinforceRun) => void) | null = null;

  private states(status: EnvironmentProcessState['status'], error: string | null = null): EnvironmentProcessState[] {
    return [{ id: 'desk', processId: 'p1', pid: 4242, status, restarts: 0, lastStartedAt: 0, lastExitCode: null, error, external: false }];
  }

  async ensure(run: ReinforceRun): Promise<EnvironmentProcessState[]> {
    this.log.push('ensure');
    this.onEnsure?.(run);
    if (this.failures > 0) {
      this.failures--;
      return this.states('failed', 'port 8787 is already in use\nmore output');
    }
    return this.states('ready');
  }

  async start(): Promise<void> {
    this.log.push('start');
  }

  async stop(_runId: string, opts: { includeKeepRunning?: boolean; processId?: string } = {}): Promise<void> {
    this.log.push(opts.includeKeepRunning ? 'stop:all' : 'stop:paused');
  }

  async restart(): Promise<void> {
    this.log.push('restart');
  }

  status(): EnvironmentProcessState[] {
    return this.states('ready');
  }

  logs(): string {
    return '';
  }

  setActive(_runId: string, active: boolean): void {
    this.log.push(`active:${active}`);
  }

  async shutdown(): Promise<void> {
    this.log.push('shutdown');
  }

  /** §14.2: nothing changed unless a test sets `changed` */
  changed: string[] = [];
  rebuildReports: RebuildReport[] = [];

  async codeChangedSince(): Promise<CodeChangeReport> {
    this.log.push('codeChangedSince');
    return { files: this.changed.slice(0, 3), count: this.changed.length, since: this.changed.length ? 1 : null, method: this.changed.length ? 'mtime' : 'none' };
  }

  async rebuildIfChanged(_run: ReinforceRun, opts: RebuildOptions): Promise<RebuildReport[]> {
    this.log.push(`rebuild:${opts.reason}`);
    return this.rebuildReports;
  }
}

/**
 * Toy LIVE environment shared by the live-* tests: a noisy sine wave `{ t, value }`. A policy predicts whether the
 * value goes up or down by the time the reward is known (`{ direction: 'up' | 'down' }`); the reward rules are
 * `correct` (+) and `wrong` (−). The reward compares step t with the last observation of the history (t + delay), so
 * the same reward code works for every reward delay.
 */

/** Deterministic noisy sine observations (LCG noise in ±0.05). */
export function sineObservations(count: number, seed = 1, startT = 0): { t: number; value: number }[] {
  let state = seed >>> 0 || 1;
  const out: { t: number; value: number }[] = [];
  for (let i = 0; i < count; i++) {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    const noise = (state / 2 ** 32 - 0.5) * 0.1;
    const t = startT + i;
    out.push({ t, value: Math.round((Math.sin(t * 0.35) + noise) * 1e4) / 1e4 });
  }
  return out;
}

export type ToyPolicy = 'alwaysUp' | 'momentum' | 'contrarian';

export function policyFileName(runtime: LiveRuntime): string {
  return runtime === 'python' ? 'policy.py' : 'policy.mjs';
}

export function rewardFileName(runtime: LiveRuntime): string {
  return runtime === 'python' ? 'reward.py' : 'reward.mjs';
}

export function rewardTestFileName(runtime: LiveRuntime): string {
  return runtime === 'python' ? 'reward_test.py' : 'reward_test.mjs';
}

/** Policy source. alwaysUp also supports `hang` (never answers) and `boom` (raises) observations and saves state. */
export function policySource(runtime: LiveRuntime, kind: ToyPolicy): string {
  if (runtime === 'python') {
    if (kind === 'alwaysUp') {
      return [
        'import json',
        'import os',
        'import time',
        '',
        '',
        'class Policy:',
        '    def __init__(self, state_dir):',
        '        self.state_dir = state_dir',
        '        self.acted = 0',
        '        self.learned = 0',
        '',
        '    def act(self, observation):',
        '        if isinstance(observation, dict) and observation.get("hang"):',
        '            time.sleep(60)',
        '        if isinstance(observation, dict) and observation.get("boom"):',
        '            raise ValueError("boom")',
        '        self.acted += 1',
        '        return {"direction": "up"}',
        '',
        '    def learn(self, observation, action, reward):',
        '        self.learned += 1',
        '',
        '    def save(self):',
        '        with open(os.path.join(self.state_dir, "state.json"), "w", encoding="utf-8") as fh:',
        '            json.dump({"acted": self.acted, "learned": self.learned, "mode": os.environ.get("LOCALCLAUDE_ACTION_MODE")}, fh)',
        '',
      ].join('\n');
    }
    const flip = kind === 'contrarian';
    return [
      'class Policy:',
      '    def __init__(self, state_dir):',
      '        self.last = None',
      '        self.rising = True',
      '',
      '    def act(self, observation):',
      '        value = observation["value"]',
      '        if self.last is not None:',
      '            self.rising = value >= self.last',
      '        self.last = value',
      `        up = ${flip ? 'not self.rising' : 'self.rising'}`,
      '        return {"direction": "up" if up else "down"}',
      '',
    ].join('\n');
  }
  if (kind === 'alwaysUp') {
    return [
      "import fs from 'node:fs';",
      "import path from 'node:path';",
      '',
      'export function createPolicy(stateDir) {',
      '  let acted = 0;',
      '  let learned = 0;',
      '  return {',
      '    act(observation) {',
      '      if (observation && observation.hang) return new Promise((resolve) => setTimeout(resolve, 60_000));',
      "      if (observation && observation.boom) throw new Error('boom');",
      '      acted++;',
      "      return { direction: 'up' };",
      '    },',
      '    learn() {',
      '      learned++;',
      '    },',
      '    save() {',
      "      fs.writeFileSync(path.join(stateDir, 'state.json'), JSON.stringify({ acted, learned, mode: process.env.LOCALCLAUDE_ACTION_MODE }));",
      '    },',
      '  };',
      '}',
      '',
    ].join('\n');
  }
  const flip = kind === 'contrarian';
  return [
    'export function createPolicy() {',
    '  let last = null;',
    '  let rising = true;',
    '  return {',
    '    act(observation) {',
    '      const value = observation.value;',
    '      if (last !== null) rising = value >= last;',
    '      last = value;',
    `      const up = ${flip ? '!rising' : 'rising'};`,
    "      return { direction: up ? 'up' : 'down' };",
    '    },',
    '  };',
    '}',
    '',
  ].join('\n');
}

export function rewardSource(runtime: LiveRuntime): string {
  if (runtime === 'python') {
    return [
      'def reward(history, t):',
      '    step = history[t]',
      '    later = history[-1]',
      '    went_up = later["observation"]["value"] >= step["observation"]["value"]',
      '    action = step.get("action") or {}',
      '    ok = (action.get("direction") == "up") == went_up',
      '    return {"breakdown": {"correct": 1 if ok else 0, "wrong": 0 if ok else 1}}',
      '',
    ].join('\n');
  }
  return [
    'export function reward(history, t) {',
    '  const step = history[t];',
    '  const later = history[history.length - 1];',
    '  const wentUp = later.observation.value >= step.observation.value;',
    "  const ok = ((step.action && step.action.direction) === 'up') === wentUp;",
    '  if (typeof step.observation.value !== "number") throw new Error("value missing");',
    '  return { breakdown: { correct: ok ? 1 : 0, wrong: ok ? 0 : 1 } };',
    '}',
    '',
  ].join('\n');
}

/** Two tests covering both rules (full) or one passing test for `correct` plus a deliberately failing one (partial). */
export function rewardTestSource(runtime: LiveRuntime, variant: 'full' | 'partial'): string {
  if (runtime === 'python') {
    const lines = [
      'def test_correct(reward):',
      '    h = [{"seq": 1, "observation": {"value": 0}, "action": {"direction": "up"}}, {"seq": 2, "observation": {"value": 1}, "action": None}]',
      '    r = reward(h, 0)["breakdown"]',
      '    assert r["correct"] == 1 and r["wrong"] == 0',
      '',
    ];
    if (variant === 'full') {
      lines.push(
        '',
        'def test_wrong(reward):',
        '    h = [{"seq": 1, "observation": {"value": 1}, "action": {"direction": "up"}}, {"seq": 2, "observation": {"value": 0}, "action": None}]',
        '    r = reward(h, 0)["breakdown"]',
        '    assert r["wrong"] == 1 and r["correct"] == 0',
        '',
      );
    } else {
      lines.push('', 'def test_fails_on_purpose():', '    raise AssertionError("expected a miss")', '');
    }
    return lines.join('\n');
  }
  const lines = [
    "import assert from 'node:assert/strict';",
    '',
    'export function testCorrect(reward) {',
    "  const h = [{ seq: 1, observation: { value: 0 }, action: { direction: 'up' } }, { seq: 2, observation: { value: 1 }, action: null }];",
    '  const r = reward(h, 0).breakdown;',
    '  assert.equal(r.correct, 1);',
    '  assert.equal(r.wrong, 0);',
    '}',
    '',
  ];
  if (variant === 'full') {
    lines.push(
      'export function testWrong(reward) {',
      "  const h = [{ seq: 1, observation: { value: 1 }, action: { direction: 'up' } }, { seq: 2, observation: { value: 0 }, action: null }];",
      '  const r = reward(h, 0).breakdown;',
      '  assert.equal(r.wrong, 1);',
      '  assert.equal(r.correct, 0);',
      '}',
      '',
    );
  } else {
    lines.push('export function testFailsOnPurpose() {', "  assert.fail('expected a miss');", '}', '');
  }
  return lines.join('\n');
}

// ───────────────────────────── environment interface (SPEC-PHASE3.md §15.1) ─────────────────────────────

/**
 * A minimal `env_client` for the toy desk server of live-interface.test.ts: `state()` / `positions()` reads and a
 * `buy(side, amount, source)` action over HTTP, base URL from LOCALCLAUDE_ENV_URL, `SOURCE_TAG()` helper.
 */
export function envClientSource(runtime: LiveRuntime, opts: { extraRead?: string | null } = {}): string {
  if (runtime === 'python') {
    return [
      'import json, os, urllib.request, urllib.error',
      '',
      'BASE_URL = os.environ.get("LOCALCLAUDE_ENV_URL", "http://127.0.0.1:8787").rstrip("/")',
      '',
      '',
      'def SOURCE_TAG():',
      '    return os.environ.get("LOCALCLAUDE_SOURCE_TAG", "rl")',
      '',
      '',
      'def _get(path):',
      '    with urllib.request.urlopen(BASE_URL + path, timeout=5) as r:',
      '        return json.load(r)',
      '',
      '',
      'def _post(path, body):',
      '    req = urllib.request.Request(BASE_URL + path, data=json.dumps(body).encode("utf-8"), method="POST", headers={"content-type": "application/json"})',
      '    try:',
      '        with urllib.request.urlopen(req, timeout=10) as r:',
      '            return json.load(r)',
      '    except urllib.error.HTTPError as e:',
      '        return json.load(e)',
      '',
      '',
      'def state():',
      '    return _get("/api/state")',
      '',
      '',
      'def positions():',
      '    return _get("/api/positions")',
      '',
      '',
      'def buy(side, amount, source=None):',
      '    return _post("/api/buy", {"side": side, "amount": amount, "source": source or SOURCE_TAG()})',
      '',
      ...(opts.extraRead ? ['', `def ${opts.extraRead}():`, `    return _get("/api/${opts.extraRead}")`, ''] : []),
    ].join('\n');
  }
  return [
    "export const BASE_URL = (process.env.LOCALCLAUDE_ENV_URL || 'http://127.0.0.1:8787').replace(/\\/$/, '');",
    '',
    "export function SOURCE_TAG() { return process.env.LOCALCLAUDE_SOURCE_TAG || 'rl'; }",
    '',
    'async function get(path) {',
    '  const res = await fetch(BASE_URL + path, { signal: AbortSignal.timeout(5000) });',
    '  if (!res.ok) throw new Error(`GET ${path}: HTTP ${res.status}`);',
    '  return res.json();',
    '}',
    '',
    'async function post(path, body) {',
    "  const res = await fetch(BASE_URL + path, { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify(body), signal: AbortSignal.timeout(10000) });",
    '  try { return await res.json(); } catch { return { ok: false, error: `HTTP ${res.status}` }; }',
    '}',
    '',
    "export function state() { return get('/api/state'); }",
    "export function positions() { return get('/api/positions'); }",
    "export function buy(side, amount, source) { return post('/api/buy', { side, amount, source: source || SOURCE_TAG() }); }",
    ...(opts.extraRead ? [`export function ${opts.extraRead}() { return get('/api/${opts.extraRead}'); }`] : []),
    '',
  ].join('\n');
}

/** Read-only smoke: state(), the given nested feed fields, positions(), and a validation-only buy (amount 0 must be rejected). */
export function envSmokeSource(runtime: LiveRuntime, fields: readonly string[]): string {
  if (runtime === 'python') {
    return [
      'import json, sys',
      'import env_client',
      '',
      `FIELDS = ${JSON.stringify(fields)}`,
      'checks = []',
      '',
      '',
      'def check(name, fn):',
      '    try:',
      '        checks.append({"name": name, "ok": True, "detail": str(fn())[:200]})',
      '    except Exception as exc:  # noqa: BLE001',
      '        checks.append({"name": name, "ok": False, "detail": f"{type(exc).__name__}: {exc}"[:300]})',
      '',
      '',
      'def field(obj, path):',
      '    for key in path.split("."):',
      '        if not isinstance(obj, dict) or key not in obj:',
      '            raise KeyError(f"missing field {path}")',
      '        obj = obj[key]',
      '    return obj',
      '',
      '',
      'S = {}',
      '',
      '',
      'def read_state():',
      '    S.update(env_client.state())',
      '    return ",".join(S.keys())',
      '',
      '',
      'def buy_validation():',
      '    r = env_client.buy("Up", 0)',
      '    if not r.get("error"):',
      '        raise AssertionError("amount 0 was not rejected")',
      '    return r["error"]',
      '',
      '',
      'check("state()", read_state)',
      'check("feed fields", lambda: ",".join(str(field(S, p)) for p in FIELDS))',
      'check("positions()", lambda: len(env_client.positions()))',
      'check("buy() validation", buy_validation)',
      'ok = all(c["ok"] for c in checks)',
      'print(json.dumps({"type": "result", "ok": ok, "checks": checks}))',
      'sys.exit(0 if ok else 1)',
      '',
    ].join('\n');
  }
  return [
    "import * as env_client from './env_client.mjs';",
    '',
    `const FIELDS = ${JSON.stringify(fields)};`,
    'const checks = [];',
    'async function check(name, fn) {',
    '  try { checks.push({ name, ok: true, detail: String(await fn()).slice(0, 200) }); }',
    '  catch (err) { checks.push({ name, ok: false, detail: String((err && err.message) || err).slice(0, 300) }); }',
    '}',
    'function field(obj, path) {',
    "  for (const key of path.split('.')) { if (obj == null || !(key in obj)) throw new Error(`missing field ${path}`); obj = obj[key]; }",
    '  return obj;',
    '}',
    'let s;',
    "await check('state()', async () => { s = await env_client.state(); return Object.keys(s).join(','); });",
    "await check('feed fields', () => FIELDS.map((p) => field(s, p)).join(','));",
    "await check('positions()', async () => (await env_client.positions()).length);",
    "await check('buy() validation', async () => { const r = await env_client.buy('Up', 0); if (!r.error) throw new Error('amount 0 was not rejected'); return r.error; });",
    'const ok = checks.every((c) => c.ok);',
    "console.log(JSON.stringify({ type: 'result', ok, checks }));",
    'process.exit(ok ? 0 : 1);',
    '',
  ].join('\n');
}

export function envNotesSource(marker = 'ENV-NOTES-MARKER'): string {
  return [
    '# Toy desk',
    '',
    `${marker}: the state has \`tick.t\` (step index) and \`tick.value\` (the noisy sine, unitless) plus \`account.cash\` (USD).`,
    '',
    '## Actions',
    '- `buy(side, amount, source)` — amount must be > 0; fills at once.',
    '',
    '## Outcomes',
    '- The next tick shows whether the value rose.',
    '',
  ].join('\n');
}

/** Writes env_client + env_smoke + ENVIRONMENT.md into a workspace (what the fake interface builder does). */
export function writeEnvironmentInterfaceFiles(ws: string, runtime: LiveRuntime, opts: { fields?: readonly string[]; marker?: string; extraRead?: string | null } = {}): void {
  const dir = path.join(ws, '.localclaude', 'live');
  const ext = runtime === 'python' ? 'py' : 'mjs';
  writeFile(path.join(dir, `env_client.${ext}`), envClientSource(runtime, { extraRead: opts.extraRead ?? null }));
  writeFile(path.join(dir, `env_smoke.${ext}`), envSmokeSource(runtime, opts.fields ?? ['tick.value', 'account.cash']));
  writeFile(path.join(dir, 'ENVIRONMENT.md'), envNotesSource(opts.marker));
}

export const TOY_RULES = [
  { id: 'correct', sign: '+' as const, weight: 1, description: 'the predicted direction was right' },
  { id: 'wrong', sign: '-' as const, weight: 1, description: 'the predicted direction was wrong' },
];

export function writeFile(file: string, content: string): void {
  fs.mkdirSync(path.dirname(file), { recursive: true });
  fs.writeFileSync(file, content, 'utf8');
}

export interface ToyFiles {
  dir: string;
  reward: string;
  rewardTest: string;
  partialRewardTest: string;
  rules: string;
  observations: string;
  samples: string;
  policyDir(version: 1 | 2): string;
}

/** Harness-level fixture folder: policies/v1 (always up), policies/v2 (momentum), reward + tests, rules.json. */
export function writeToyHarnessFiles(dir: string, runtime: LiveRuntime): ToyFiles {
  const policyDir = (version: 1 | 2) => path.join(dir, 'policies', `v${version}`);
  writeFile(path.join(policyDir(1), policyFileName(runtime)), policySource(runtime, 'alwaysUp'));
  writeFile(path.join(policyDir(2), policyFileName(runtime)), policySource(runtime, 'momentum'));
  const ext = runtime === 'python' ? 'py' : 'mjs';
  const files: ToyFiles = {
    dir,
    reward: path.join(dir, rewardFileName(runtime)),
    rewardTest: path.join(dir, rewardTestFileName(runtime)),
    partialRewardTest: path.join(dir, `reward_partial_test.${ext}`),
    rules: path.join(dir, 'rules.json'),
    observations: path.join(dir, 'observations.jsonl'),
    samples: path.join(dir, 'samples.jsonl'),
    policyDir,
  };
  writeFile(files.reward, rewardSource(runtime));
  writeFile(files.rewardTest, rewardTestSource(runtime, 'full'));
  writeFile(files.partialRewardTest, rewardTestSource(runtime, 'partial'));
  writeFile(files.rules, `${JSON.stringify({ rewardRules: TOY_RULES }, null, 2)}\n`);
  return files;
}
