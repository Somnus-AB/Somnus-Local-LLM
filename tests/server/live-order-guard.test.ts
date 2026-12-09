import { execFile } from 'node:child_process';
import fs from 'node:fs';
import http from 'node:http';
import type { AddressInfo } from 'node:net';
import os from 'node:os';
import path from 'node:path';
import { pathToFileURL } from 'node:url';
import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import { DecisionError, PolicyRunner, activeHarnessPids, killAllHarnessProcesses, runDryrun } from '../../src/server/reinforce/live/harness';
import { harnessEnv, resolveHarnessDir, resolveInterpreter, type LiveRuntime } from '../../src/server/reinforce/live/paths';
import { policyFileName, writeFile } from './live-fixtures';

/**
 * Order guard of the LIVE harness: outside LOCALCLAUDE_ACTION_MODE=live a policy that sends an order itself (POST …)
 * is blocked before anything reaches the network — the dry run counts it as a trade intent (`blockedOrders`, `trades`)
 * and reports how every decision signal behaved (`signalStats`). GET requests and the Ollama server of LLM policies
 * stay reachable; a live runner is not guarded.
 */

interface Recorded {
  method: string;
  url: string;
}

interface Recorder {
  url: string;
  requests: Recorded[];
  close(): Promise<void>;
}

/** A tiny local HTTP server (127.0.0.1, port 0) that records every request it receives. */
async function startRecorder(): Promise<Recorder> {
  const requests: Recorded[] = [];
  const server = http.createServer((req, res) => {
    requests.push({ method: req.method ?? '', url: req.url ?? '' });
    req.resume();
    req.on('end', () => {
      const url = req.url ?? '';
      const body = url.startsWith('/api/generate') ? { response: 'up' } : url.startsWith('/api/buy') ? { ok: true, filled: true } : { tick: 1 };
      res.writeHead(200, { 'content-type': 'application/json', connection: 'close' });
      res.end(JSON.stringify(body));
    });
  });
  await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
  const { port } = server.address() as AddressInfo;
  return {
    url: `http://127.0.0.1:${port}`,
    requests,
    close: () =>
      new Promise<void>((resolve) => {
        server.closeAllConnections();
        server.close(() => resolve());
      }),
  };
}

let root: string;
let desk: Recorder;
let ollama: Recorder;
const available: Record<LiveRuntime, boolean> = {
  python: await resolveInterpreter('python', os.tmpdir()).then(() => true, () => false),
  node: await resolveInterpreter('node', os.tmpdir()).then(() => true, () => false),
};

beforeAll(async () => {
  root = fs.mkdtempSync(path.join(os.tmpdir(), 'lc-order-guard-'));
  desk = await startRecorder();
  ollama = await startRecorder();
});

afterAll(async () => {
  await killAllHarnessProcesses();
  await desk?.close();
  await ollama?.close();
  fs.rmSync(root, { recursive: true, force: true, maxRetries: 20, retryDelay: 100 });
});

/** Requests the desk received since `from` (an index into desk.requests). */
function deskSince(from: number): Recorded[] {
  return desk.requests.slice(from);
}

/**
 * A policy that reads the desk (GET) on every act() and, depending on observation.mode, sends an order itself:
 * post_swallow (catches the failure, says traded false), post_traded (catches it, says traded true), post_raise (lets
 * it raise), shadow_traded (no request, traded true — the shadow contract), llm (POSTs to the Ollama URL) or hold.
 */
function orderingPolicySource(runtime: LiveRuntime): string {
  if (runtime === 'python') {
    return [
      'import json, os, urllib.request',
      '',
      'BASE = os.environ.get("LOCALCLAUDE_ENV_URL", "").rstrip("/")',
      'OLLAMA = os.environ.get("LOCALCLAUDE_OLLAMA_URL", "").rstrip("/")',
      '',
      '',
      'def _get(path):',
      '    with urllib.request.urlopen(BASE + path, timeout=5) as r:',
      '        return json.load(r)',
      '',
      '',
      'def _post(url, body):',
      '    req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), method="POST", headers={"content-type": "application/json"})',
      '    with urllib.request.urlopen(req, timeout=5) as r:',
      '        return json.load(r)',
      '',
      '',
      'def _order():',
      '    return _post(BASE + "/api/buy", {"side": "Up", "amount": 5, "source": os.environ.get("LOCALCLAUDE_SOURCE_TAG", "rl")})',
      '',
      '',
      'class Policy:',
      '    def __init__(self, state_dir):',
      '        self.state_dir = state_dir',
      '',
      '    def act(self, observation):',
      '        mode = observation.get("mode", "hold")',
      '        _get("/api/state?t=%s" % observation.get("t"))',
      '        signals = {"constant": 0, "varying": observation.get("value", 0), "mode": mode}',
      '        traded = False',
      '        if mode == "post_swallow":',
      '            try:',
      '                _order()',
      '            except Exception:',
      '                pass',
      '        elif mode == "post_traded":',
      '            try:',
      '                _order()',
      '            except Exception:',
      '                pass',
      '            traded = True',
      '        elif mode == "post_raise":',
      '            _order()',
      '            traded = True',
      '        elif mode == "shadow_traded":',
      '            traded = True',
      '        elif mode == "llm":',
      '            answer = _post(OLLAMA + "/api/generate", {"model": "m", "prompt": "up or down?", "stream": False})',
      '            signals["llm"] = answer.get("response", "")',
      '        return {"direction": "up", "reasoning": "mode " + mode, "signals": signals, "traded": traded}',
      '',
    ].join('\n');
  }
  return [
    "import { request } from 'node:http';",
    '',
    "const BASE = (process.env.LOCALCLAUDE_ENV_URL || '').replace(/\\/$/, '');",
    "const OLLAMA = (process.env.LOCALCLAUDE_OLLAMA_URL || '').replace(/\\/$/, '');",
    '',
    'async function get(p) {',
    '  const res = await fetch(BASE + p);',
    '  return res.json();',
    '}',
    '',
    'async function post(url, body) {',
    "  const res = await fetch(url, { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify(body) });",
    '  return res.json();',
    '}',
    '',
    '// the node:http path (named import, patched through syncBuiltinESMExports)',
    'function httpPost(url, body) {',
    '  return new Promise((resolve, reject) => {',
    '    try {',
    "      const req = request(url, { method: 'POST', headers: { 'content-type': 'application/json' } }, (res) => { res.resume(); res.on('end', resolve); });",
    "      req.on('error', reject);",
    '      req.end(JSON.stringify(body));',
    '    } catch (err) {',
    '      reject(err);',
    '    }',
    '  });',
    '}',
    '',
    "const order = () => ({ side: 'Up', amount: 5, source: process.env.LOCALCLAUDE_SOURCE_TAG || 'rl' });",
    '',
    'export function createPolicy() {',
    '  return {',
    '    async act(observation) {',
    "      const mode = observation.mode || 'hold';",
    '      await get(`/api/state?t=${observation.t}`);',
    '      const signals = { constant: 0, varying: observation.value ?? 0, mode };',
    '      let traded = false;',
    "      if (mode === 'post_swallow') {",
    "        try { await httpPost(BASE + '/api/buy', order()); } catch {}",
    "      } else if (mode === 'post_traded') {",
    "        try { await post(BASE + '/api/buy', order()); } catch {}",
    '        traded = true;',
    "      } else if (mode === 'post_raise') {",
    "        await post(BASE + '/api/buy', order());",
    '        traded = true;',
    "      } else if (mode === 'shadow_traded') {",
    '        traded = true;',
    "      } else if (mode === 'llm') {",
    "        const answer = await post(OLLAMA + '/api/generate', { model: 'm', prompt: 'up or down?', stream: false });",
    "        signals.llm = answer.response || '';",
    '      }',
    "      return { direction: 'up', reasoning: `mode ${mode}`, signals, traded };",
    '    },',
    '  };',
    '}',
    '',
  ].join('\n');
}

function writeSamples(file: string, rows: Record<string, unknown>[]): string {
  writeFile(file, `${rows.map((r) => JSON.stringify(r)).join('\n')}\n`);
  return file;
}

describe.for(['python', 'node'] as const)('order guard (%s)', (runtime) => {
  let dir: string;
  let policyDir: string;
  let rulesFile: string;

  beforeAll(() => {
    if (!available[runtime]) return;
    dir = path.join(root, runtime);
    policyDir = path.join(dir, 'policies', 'v1');
    writeFile(path.join(policyDir, policyFileName(runtime)), orderingPolicySource(runtime));
    rulesFile = path.join(dir, 'rules.json');
    writeFile(rulesFile, JSON.stringify([{ id: 'profit', sign: '+', weight: 1 }]));
  });

  function dryrun(samplesFile: string, env: Record<string, string | undefined> = {}) {
    return runDryrun({
      runtime,
      workspace: dir,
      policyDir,
      rewardFile: null,
      rulesFile,
      delay: 1,
      dataFile: path.join(dir, 'no-observations-yet.jsonl'),
      samplesFile,
      missing: 'null',
      timeoutMs: 60_000,
      env: { LOCALCLAUDE_ENV_URL: desk.url, LOCALCLAUDE_SOURCE_TAG: 'rl-v1', LOCALCLAUDE_OLLAMA_URL: ollama.url, ...env },
    });
  }

  it.skipIf(!available[runtime])('blocks the orders a policy sends in a dry run, counts them as trade intents once and keeps GETs working', async () => {
    const samples = writeSamples(path.join(dir, 'samples.jsonl'), [
      { t: 1, value: 0.1, mode: 'hold' },
      { t: 2, value: 0.2, mode: 'post_swallow' },
      { t: 3, value: 0.2, mode: 'post_traded' },
      { t: 4, value: 0.4, mode: 'post_raise' },
      { t: 5, value: 0.5, mode: 'shadow_traded' },
      { t: 6, value: 0.1, mode: 'hold' },
    ]);
    const from = desk.requests.length;
    const dry = await dryrun(samples);
    // the server never saw an order — but every GET the policy made reached it
    const seen = deskSince(from);
    expect(seen.filter((r) => r.method !== 'GET')).toEqual([]);
    expect(seen.filter((r) => r.method === 'GET' && r.url.startsWith('/api/state'))).toHaveLength(6);
    // post_swallow, post_traded, post_raise attempted an order; post_traded + shadow_traded said traded: true
    expect(dry.blockedOrders).toBe(3);
    expect(dry.trades).toBe(4);
    // an act() that fails with its own blocked order is not a policy error
    expect(dry).toMatchObject({ ok: true, source: 'samples', observations: 6, steps: 5, errors: [], explained: 5 });
    expect(dry.signalStats).toEqual({
      constant: { distinct: 1, numeric: true, min: 0, max: 0, examples: [0] },
      varying: { distinct: 3, numeric: true, min: 0.1, max: 0.5, examples: [0.1, 0.2, 0.5] },
      mode: { distinct: 4, numeric: false, min: null, max: null, examples: ['hold', 'post_swallow', 'post_traded'] },
    });
  });

  it.skipIf(!available[runtime])('counts a decision that says "traded": true without executing it once, and reports no signal stats without signals', async () => {
    const samples = writeSamples(path.join(dir, 'shadow-samples.jsonl'), [
      { t: 1, value: 1, mode: 'shadow_traded' },
      { t: 2, value: 2, mode: 'shadow_traded' },
      { t: 3, value: 3, mode: 'hold' },
    ]);
    const dry = await dryrun(samples);
    expect(dry).toMatchObject({ ok: true, trades: 2, blockedOrders: 0, errors: [] });
    expect(dry.signalStats.varying).toEqual({ distinct: 3, numeric: true, min: 1, max: 3, examples: [1, 2, 3] });

    // a policy without signals: signalStats is {}
    const plainDir = path.join(dir, 'policies', 'plain');
    writeFile(
      path.join(plainDir, policyFileName(runtime)),
      runtime === 'python'
        ? 'class Policy:\n    def __init__(self, state_dir):\n        pass\n\n    def act(self, observation):\n        return {"direction": "up"}\n'
        : "export function createPolicy() { return { act() { return { direction: 'up' }; } }; }\n",
    );
    const plain = await runDryrun({
      runtime,
      workspace: dir,
      policyDir: plainDir,
      rewardFile: null,
      rulesFile,
      delay: 1,
      dataFile: path.join(dir, 'no-observations-yet.jsonl'),
      samplesFile: samples,
      missing: 'null',
      timeoutMs: 60_000,
    });
    expect(plain).toMatchObject({ ok: true, trades: 0, blockedOrders: 0, signalStats: {} });
  });

  it.skipIf(!available[runtime])('lets LLM policies call the Ollama server (LOCALCLAUDE_OLLAMA_URL) while orders stay blocked', async () => {
    const samples = writeSamples(path.join(dir, 'llm-samples.jsonl'), [
      { t: 1, value: 0.1, mode: 'llm' },
      { t: 2, value: 0.2, mode: 'llm' },
      { t: 3, value: 0.3, mode: 'post_traded' },
    ]);
    const deskFrom = desk.requests.length;
    const ollamaFrom = ollama.requests.length;
    const dry = await dryrun(samples);
    expect(dry).toMatchObject({ ok: true, errors: [], blockedOrders: 1, trades: 1 });
    expect(ollama.requests.slice(ollamaFrom)).toEqual([
      { method: 'POST', url: '/api/generate' },
      { method: 'POST', url: '/api/generate' },
    ]);
    expect(deskSince(deskFrom).filter((r) => r.method !== 'GET')).toEqual([]);
    expect(dry.signalStats.llm).toEqual({ distinct: 1, numeric: false, min: null, max: null, examples: ['up'] });
  });

  it.skipIf(!available[runtime])('guards a shadow runner (the blocked order surfaces as the decision error) but not a live runner', async () => {
    const shadow = new PolicyRunner({
      runtime,
      workspace: dir,
      version: 1,
      policyDir,
      stateDir: path.join(dir, 'state', 'shadow'),
      actionMode: 'shadow',
      decisionTimeoutMs: 15_000,
      env: { LOCALCLAUDE_ENV_URL: desk.url, LOCALCLAUDE_SOURCE_TAG: 'rl-v1' },
    });
    const from = desk.requests.length;
    try {
      await shadow.start();
      expect(await shadow.act(1, { t: 1, value: 0.3, mode: 'post_traded' })).toMatchObject({ traded: true });
      const failure = await shadow.act(2, { t: 2, value: 0.3, mode: 'post_raise' }).then(
        () => null,
        (err: unknown) => err,
      );
      expect(failure).toBeInstanceOf(DecisionError);
      expect((failure as DecisionError).message).toMatch(/POST http:\/\/127\.0\.0\.1:\d+\/api\/buy was blocked/);
      expect((failure as DecisionError).message).toMatch(/only sent in live mode/);
    } finally {
      await shadow.stop({ save: false });
    }
    expect(deskSince(from).filter((r) => r.method !== 'GET')).toEqual([]);

    const live = new PolicyRunner({
      runtime,
      workspace: dir,
      version: 1,
      policyDir,
      stateDir: path.join(dir, 'state', 'live'),
      actionMode: 'live',
      decisionTimeoutMs: 15_000,
      env: { LOCALCLAUDE_ENV_URL: desk.url, LOCALCLAUDE_SOURCE_TAG: 'rl-v1' },
    });
    const liveFrom = desk.requests.length;
    try {
      await live.start();
      expect(await live.act(1, { t: 1, value: 0.3, mode: 'post_raise' })).toMatchObject({ traded: true });
    } finally {
      await live.stop({ save: false });
    }
    expect(deskSince(liveFrom).filter((r) => r.method === 'POST')).toEqual([{ method: 'POST', url: '/api/buy' }]);
  });

  it.skipIf(!available[runtime])('installs the guard only outside live mode (unset counts as not live) and never twice', async () => {
    const interpreter = await resolveInterpreter(runtime, dir);
    const script =
      runtime === 'python'
        ? [
            'import http.client, json, os, urllib.request',
            'from localclaude_live import protocol as p',
            'installed = [p.install_order_guard(), p.install_order_guard()]',
            'inner = getattr(http.client.HTTPConnection.putrequest, "__wrapped__", None)',
            'twice = bool(getattr(inner, "_localclaude_order_guard", False))',
            'req = urllib.request.Request(os.environ["DESK"] + "/api/buy", data=b"{}", method="POST", headers={"content-type": "application/json"})',
            'try:',
            '    with urllib.request.urlopen(req, timeout=5) as r:',
            '        post = r.status',
            'except Exception as exc:',
            '    post = "blocked" if p.is_order_blocked(exc) else repr(exc)',
            'with urllib.request.urlopen(os.environ["DESK"] + "/api/state?direct=1", timeout=5) as r:',
            '    get = r.status',
            'print(json.dumps({"installed": installed, "active": p.order_guard_active(), "twice": twice, "post": post, "get": get, "blocked": p.blocked_order_count()}))',
          ].join('\n')
        : [
            `const p = await import(${JSON.stringify(pathToFileURL(path.join(resolveHarnessDir('node')!, 'protocol.mjs')).href)});`,
            'const installed = [p.installOrderGuard(), p.installOrderGuard()];',
            'let post;',
            "try { const r = await fetch(process.env.DESK + '/api/buy', { method: 'POST', body: '{}' }); post = r.status; }",
            "catch (err) { post = p.isOrderBlocked(err) ? 'blocked' : String(err); }",
            "const get = (await fetch(process.env.DESK + '/api/state?direct=1')).status;",
            'console.log(JSON.stringify({ installed, active: installed[0], post, get, blocked: p.blockedOrderCount() }));',
          ].join('\n');
    const args = runtime === 'python' ? [...interpreter.args, '-c', script] : [...interpreter.args, '--input-type=module', '-e', script];
    const run = (mode: string | undefined) =>
      new Promise<Record<string, unknown>>((resolve, reject) => {
        execFile(interpreter.file, args, { env: harnessEnv(interpreter, { LOCALCLAUDE_ACTION_MODE: mode, DESK: desk.url }), timeout: 30_000 }, (err, stdout, stderr) => {
          if (err) reject(new Error(`${err.message}\n${stderr}`));
          else resolve(JSON.parse(stdout.trim().split('\n').pop() ?? '{}') as Record<string, unknown>);
        });
      });
    const from = desk.requests.length;
    const live = await run('live');
    expect(live).toMatchObject({ installed: [false, false], active: false, post: 200, get: 200, blocked: 0 });
    expect(deskSince(from).filter((r) => r.method === 'POST')).toHaveLength(1);
    for (const mode of ['shadow', undefined, 'LIVE']) {
      const before = desk.requests.length;
      const guarded = await run(mode);
      expect(guarded).toMatchObject({ installed: [true, true], active: true, post: 'blocked', get: 200, blocked: 1 });
      if (runtime === 'python') expect(guarded.twice).toBe(false);
      expect(deskSince(before).map((r) => r.method)).toEqual(['GET']);
    }
  });

  it.skipIf(!available[runtime])('caps live orders to the environment within the round length (SPEC-PHASE3.md §18.3 safety net)', async () => {
    const interpreter = await resolveInterpreter(runtime, dir);
    const script =
      runtime === 'python'
        ? [
            'import json, os, urllib.request',
            'from localclaude_live import protocol as p',
            'installed = [p.install_order_cap(), p.install_order_cap()]',
            'def post(url):',
            '    req = urllib.request.Request(url, data=b"{}", method="POST", headers={"content-type": "application/json"})',
            '    try:',
            '        with urllib.request.urlopen(req, timeout=5) as r:',
            '            return r.status',
            '    except Exception as exc:',
            '        return "capped" if p.ORDER_CAP_MARKER in str(exc) else repr(exc)',
            'posts = [post(os.environ["DESK"] + "/api/buy") for _ in range(3)]',
            'llm = post(os.environ["OLLAMA"] + "/api/generate")',
            'with urllib.request.urlopen(os.environ["DESK"] + "/api/state?cap=1", timeout=5) as r:',
            '    get = r.status',
            'print(json.dumps({"installed": installed, "posts": posts, "llm": llm, "get": get, "blocked": p.order_cap_blocked_count()}))',
          ].join('\n')
        : [
            `const p = await import(${JSON.stringify(pathToFileURL(path.join(resolveHarnessDir('node')!, 'protocol.mjs')).href)});`,
            'const installed = [p.installOrderCap(), p.installOrderCap()];',
            'const post = async (url) => {',
            "  try { return (await fetch(url, { method: 'POST', body: '{}' })).status; }",
            "  catch (err) { return String(err && err.message).includes(p.ORDER_CAP_MARKER) ? 'capped' : String(err); }",
            '};',
            'const posts = [];',
            "for (let i = 0; i < 3; i++) posts.push(await post(process.env.DESK + '/api/buy'));",
            "const llm = await post(process.env.OLLAMA + '/api/generate');",
            "const get = (await fetch(process.env.DESK + '/api/state?cap=1')).status;",
            'console.log(JSON.stringify({ installed, posts, llm, get, blocked: p.orderCapBlockedCount() }));',
          ].join('\n');
    const args = runtime === 'python' ? [...interpreter.args, '-c', script] : [...interpreter.args, '--input-type=module', '-e', script];
    const run = (mode: string) =>
      new Promise<Record<string, unknown>>((resolve, reject) => {
        execFile(
          interpreter.file,
          args,
          {
            env: harnessEnv(interpreter, {
              LOCALCLAUDE_ACTION_MODE: mode,
              LOCALCLAUDE_ORDER_CAP: '2',
              LOCALCLAUDE_ORDER_CAP_WINDOW_SECONDS: '60',
              LOCALCLAUDE_ENV_URL: desk.url,
              LOCALCLAUDE_OLLAMA_URL: ollama.url,
              DESK: desk.url,
              OLLAMA: ollama.url,
            }),
            timeout: 30_000,
          },
          (err, stdout, stderr) => {
            if (err) reject(new Error(`${err.message}\n${stderr}`));
            else resolve(JSON.parse(stdout.trim().split('\n').pop() ?? '{}') as Record<string, unknown>);
          },
        );
      });
    const from = desk.requests.length;
    // live: two orders go through, the third within the window is capped; the LLM server and GETs are never counted
    expect(await run('live')).toMatchObject({ installed: [true, true], posts: [200, 200, 'capped'], llm: 200, get: 200, blocked: 1 });
    expect(deskSince(from).filter((r) => r.method === 'POST')).toHaveLength(2);
    // outside live mode the cap does not install (the order guard blocks everything there)
    expect(await run('shadow')).toMatchObject({ installed: [false, false], posts: [200, 200, 200], blocked: 0 });
  });

  it.skipIf(!available[runtime])('leaves no harness process behind', () => {
    expect(activeHarnessPids()).toEqual([]);
  });
});
