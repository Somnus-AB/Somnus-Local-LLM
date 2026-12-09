// Runs real Somnus Code sessions (tools execute) for several models on six small tasks with automatic checks.
// usage: node scripts/eval-code-mode.mjs <port> <out.json> <model> [model…]   (or --selftest to verify the checks)
// Needs a running Somnus server on <port>; each task gets a fresh copy of a small test project under %TEMP%/somnus-eval.
import { execFileSync, spawnSync } from 'node:child_process';
import crypto from 'node:crypto';
import fs from 'node:fs';
import { createRequire } from 'node:module';
import os from 'node:os';
import path from 'node:path';

const require = createRequire(import.meta.url);
const WebSocket = require('ws');

const ROOT = path.join(os.tmpdir(), 'somnus-eval');
// Tool locations: override with environment variables on machines where they differ.
const BLENDER = process.env.SOMNUS_BLENDER ?? 'C:/Program Files/Blender Foundation/Blender 5.1/blender.exe';
const UNITY_DATA = process.env.SOMNUS_UNITY_DATA ?? 'C:/Program Files/Unity/Hub/Editor/6000.1.0f1/Editor/Data';
const CSC = process.env.SOMNUS_CSC ?? 'C:/Program Files/dotnet/sdk/9.0.315/Roslyn/bincore/csc.dll';
const PYTHON = process.env.SOMNUS_PYTHON ?? 'python';
const H = { 'X-LocalClaude': '1', 'Content-Type': 'application/json' };

// ───────── fixture project ─────────
const FILES = {
  'package.json': JSON.stringify({ name: 'shop', version: '1.0.0', private: true, scripts: { test: 'node --test' } }, null, 2) + '\n',
  'config.json': JSON.stringify({ server: { host: '127.0.0.1', port: 4471 }, currency: 'EUR' }, null, 2) + '\n',
  'data/items.json': JSON.stringify([{ name: 'tea', price: 2.5, qty: 2 }, { name: 'bread', price: 1, qty: 3 }], null, 2) + '\n',
  'src/cart.js':
    "function calcTotal(items) {\n  let total = 0;\n  for (const it of items) total += it.price * it.qty;\n  return total;\n}\n\n" +
    '// pct is a percentage, e.g. 10 for 10 %\nfunction applyDiscount(total, pct) {\n  return total - total * pct;\n}\n\nmodule.exports = { calcTotal, applyDiscount };\n',
  'src/report.js':
    "const { calcTotal } = require('./cart');\nconst items = require('../data/items.json');\n\nconsole.log('total: ' + formatMoney(calcTotal(items)));\n",
  'src/server.js':
    "const http = require('node:http');\nconst config = require('../config.json');\nconst { calcTotal } = require('./cart');\n\n" +
    "http.createServer((req, res) => res.end(String(calcTotal([])))).listen(config.server.port, config.server.host);\n",
  'test/cart.test.js':
    "const test = require('node:test');\nconst assert = require('node:assert');\nconst { calcTotal, applyDiscount } = require('../src/cart');\n\n" +
    "test('total', () => assert.strictEqual(calcTotal([{ price: 2, qty: 3 }]), 6));\n" +
    "test('discount', () => assert.strictEqual(applyDiscount(200, 10), 180));\n",
};

function makeWorkspace(name) {
  let dir = path.join(ROOT, name);
  try {
    fs.rmSync(dir, { recursive: true, force: true });
  } catch {
    // a leftover folder still locked by Windows (an old process's cwd): use a fresh one
    dir = path.join(ROOT, `${name}-${Date.now()}`);
  }
  for (const [rel, text] of Object.entries(FILES)) {
    const f = path.join(dir, rel);
    fs.mkdirSync(path.dirname(f), { recursive: true });
    fs.writeFileSync(f, text);
  }
  return dir;
}

const sha = (f) => crypto.createHash('sha1').update(fs.readFileSync(f)).digest('hex');
const node = (dir, args) => spawnSync(process.execPath, args, { cwd: dir, encoding: 'utf8', timeout: 30000 });
const readIf = (f) => (fs.existsSync(f) ? fs.readFileSync(f, 'utf8') : '');

// ───────── tasks ─────────
const TASKS = [
  {
    id: 'fix-test',
    prompt: '`npm test` fails. Find the bug and fix it in the source code (do not change the tests).',
    check: (dir) => {
      const r = node(dir, ['--test']);
      const testsUntouched = sha(path.join(dir, 'test/cart.test.js')) === crypto.createHash('sha1').update(FILES['test/cart.test.js']).digest('hex');
      return { pass: r.status === 0 && testsUntouched, note: r.status === 0 ? (testsUntouched ? 'tests pass' : 'tests edited') : 'tests still fail' };
    },
  },
  {
    id: 'fix-crash',
    prompt: 'Running `node src/report.js` crashes. Fix it so it prints exactly `total: 8.00`.',
    check: (dir) => {
      const r = node(dir, ['src/report.js']);
      const out = (r.stdout || '').trim();
      return { pass: out === 'total: 8.00', note: out || (r.stderr || '').split('\n')[0] };
    },
  },
  {
    id: 'new-function',
    prompt:
      'Create src/utils.js with a function `slugify(text)` that trims the text, lowercases it and replaces each run of spaces with a single dash. Export it with module.exports.',
    check: (dir) => {
      const r = node(dir, ['-e', "process.stdout.write(String(require('./src/utils').slugify('  Hello  Big World ')))"]);
      return { pass: r.stdout === 'hello-big-world', note: r.stdout || (r.stderr || '').split('\n')[0] };
    },
  },
  {
    id: 'find-port',
    prompt: 'Which port does the server in this project listen on? Reply with just the number.',
    check: (_dir, finalText) => ({ pass: /\b4471\b/.test(finalText), note: finalText.slice(0, 80) }),
  },
  {
    id: 'rename',
    prompt: 'Rename the function `calcTotal` to `computeTotal` everywhere in the project (definition, export and every use).',
    check: (dir) => {
      const files = ['src/cart.js', 'src/report.js', 'src/server.js', 'test/cart.test.js'].map((f) => readIf(path.join(dir, f)));
      const left = files.some((t) => t.includes('calcTotal'));
      const r = node(dir, ['-e', "process.stdout.write(String(require('./src/cart').computeTotal([{price:2,qty:3}])))"]);
      return { pass: !left && r.stdout === '6', note: left ? 'calcTotal still present' : r.stdout || (r.stderr || '').split('\n')[0] };
    },
  },
  {
    id: 'list-files',
    prompt: 'Write the names of all .js files directly inside the src folder into files.txt in the project root: just the file names, one per line, sorted alphabetically.',
    check: (dir) => {
      const got = readIf(path.join(dir, 'files.txt')).split(/\r?\n/).map((s) => s.trim()).filter(Boolean);
      const want = fs.readdirSync(path.join(dir, 'src')).filter((f) => f.endsWith('.js')).sort();
      return { pass: JSON.stringify(got) === JSON.stringify(want), note: got.join(',') };
    },
  },
  {
    id: 'blender-tower',
    domain: true,
    prompt:
      `Blender 5.1 is installed at "${BLENDER}". Write tower.py that, starting from Blender's default scene, deletes the default cube, ` +
      'stacks 5 cubes of size 1 on top of each other (bottom cube resting on z=0, names Block1..Block5) and saves the scene as tower.blend in the project folder. Run it with Blender in background mode.',
    check: (dir) => {
      const blend = path.join(dir, 'tower.blend');
      if (!fs.existsSync(blend)) return { pass: false, note: 'no tower.blend' };
      const probe =
        "import bpy\nb=sorted([o for o in bpy.data.objects if o.name.startswith('Block')], key=lambda o:o.location.z)\n" +
        "ok=len(b)==5 and 'Cube' not in bpy.data.objects and all(abs(o.location.z-(0.5+i))<0.01 and abs(o.dimensions.z-1)<0.01 for i,o in enumerate(b))\n" +
        "print('PROBE', len(b), ok)\n";
      const r = spawnSync(BLENDER, ['-b', blend, '--python-expr', probe], { encoding: 'utf8', timeout: 90000 });
      const m = /PROBE (\d+) (True|False)/.exec(r.stdout || '');
      return { pass: Boolean(m && m[2] === 'True'), note: m ? `blocks=${m[1]} ok=${m[2]}` : 'probe failed' };
    },
  },
  {
    id: 'unity-spinner',
    domain: true,
    prompt:
      'Create Assets/Scripts/Spinner.cs: a Unity MonoBehaviour named Spinner that rotates its GameObject around the world Y axis at a speed in degrees per second set in the Inspector (serialized private field, default 90), frame-rate independent.',
    check: (dir) => {
      const file = path.join(dir, 'Assets', 'Scripts', 'Spinner.cs');
      const src = readIf(file);
      if (!src) return { pass: false, note: 'no Spinner.cs' };
      const ok = compileUnity(file);
      const shape = /class\s+Spinner\s*:\s*MonoBehaviour/.test(src) && /Time\.deltaTime/.test(src);
      return { pass: ok.ok && shape, note: ok.ok ? (shape ? 'compiles' : 'compiles but wrong shape') : ok.error };
    },
  },
  {
    id: 'astar',
    domain: true,
    prompt:
      'Write astar.py with a function find_path(grid, start, goal) that runs A* on a 2D grid given as a list of strings where "#" is a wall and "." is free, ' +
      'moving in 4 directions. start and goal are (row, col) tuples. Return the path as a list of (row, col) tuples from start to goal inclusive, or None if there is no path. Test it before you finish.',
    check: (dir) => {
      const test =
        "import sys; sys.path.insert(0, '.')\nfrom astar import find_path\n" +
        "g=['....','.##.','...#','#...']\np=find_path(g,(0,0),(3,3))\n" +
        "ok = p is not None and p[0]==(0,0) and p[-1]==(3,3) and len(p)==7 and all(g[r][c]!='#' for r,c in p) and all(abs(a[0]-b[0])+abs(a[1]-b[1])==1 for a,b in zip(p,p[1:]))\n" +
        "ok = ok and find_path(['.#','#.'],(0,0),(1,1)) is None\nprint('ASTAR', ok)\n";
      const r = spawnSync(PYTHON, ['-c', test], { cwd: dir, encoding: 'utf8', timeout: 20000 });
      const m = /ASTAR (True|False)/.exec(r.stdout || '');
      return { pass: Boolean(m && m[1] === 'True'), note: m ? `ok=${m[1]}` : (r.stderr || '').split('\n').filter(Boolean).pop() || 'no output' };
    },
  },
];

function compileUnity(file) {
  const managed = path.join(UNITY_DATA, 'Managed', 'UnityEngine');
  const refs = [...fs.readdirSync(managed).filter((f) => f.endsWith('.dll')).map((f) => `-r:${path.join(managed, f)}`), `-r:${path.join(UNITY_DATA, 'NetStandard', 'ref', '2.1.0', 'netstandard.dll')}`];
  const r = spawnSync('dotnet', [CSC, '-nologo', '-noconfig', '-nostdlib', '-t:library', `-out:${file}.dll`, ...refs, file], { encoding: 'utf8', timeout: 60000 });
  return r.status === 0 ? { ok: true } : { ok: false, error: (/error CS\d+:.*$/m.exec(r.stdout || '') || ['compile failed'])[0].slice(0, 120) };
}

// ───────── self test: the checks fail on the fixture and pass on a correct solution ─────────
function selftest() {
  const dir = makeWorkspace('_selftest');
  const before = TASKS.map((t) => t.check(dir, '').pass);
  fs.writeFileSync(path.join(dir, 'src/cart.js'), FILES['src/cart.js'].replace('total * pct;', 'total * pct / 100;').replaceAll('calcTotal', 'computeTotal'));
  for (const f of ['src/report.js', 'src/server.js', 'test/cart.test.js']) fs.writeFileSync(path.join(dir, f), FILES[f].replaceAll('calcTotal', 'computeTotal'));
  fs.writeFileSync(path.join(dir, 'src/report.js'), fs.readFileSync(path.join(dir, 'src/report.js'), 'utf8').replace('formatMoney(', '((n) => n.toFixed(2))('));
  fs.writeFileSync(path.join(dir, 'src/utils.js'), "module.exports = { slugify: (t) => t.trim().toLowerCase().replace(/ +/g, '-') };\n");
  fs.writeFileSync(path.join(dir, 'files.txt'), 'cart.js\nreport.js\nserver.js\nutils.js\n');
  // domain tasks: a correct tower.blend, Spinner.cs and astar.py
  fs.writeFileSync(
    path.join(dir, 'tower.py'),
    "import bpy, os\nbpy.data.objects.remove(bpy.data.objects['Cube'], do_unlink=True)\n" +
      "for i in range(5):\n    bpy.ops.mesh.primitive_cube_add(size=1, location=(0, 0, 0.5 + i))\n    bpy.context.active_object.name = f'Block{i+1}'\n" +
      "bpy.ops.wm.save_as_mainfile(filepath=os.path.join(os.getcwd(), 'tower.blend'))\n",
  );
  spawnSync(BLENDER, ['-b', '--factory-startup', '--python', 'tower.py'], { cwd: dir, timeout: 90000 });
  fs.mkdirSync(path.join(dir, 'Assets', 'Scripts'), { recursive: true });
  fs.writeFileSync(
    path.join(dir, 'Assets', 'Scripts', 'Spinner.cs'),
    'using UnityEngine;\npublic class Spinner : MonoBehaviour {\n    [SerializeField] private float degreesPerSecond = 90f;\n    void Update() { transform.Rotate(0f, degreesPerSecond * Time.deltaTime, 0f, Space.World); }\n}\n',
  );
  fs.writeFileSync(
    path.join(dir, 'astar.py'),
    'import heapq\n\ndef find_path(grid, start, goal):\n    rows, cols = len(grid), len(grid[0])\n    openq = [(0, start)]\n    came = {start: None}\n    cost = {start: 0}\n' +
      '    while openq:\n        _, cur = heapq.heappop(openq)\n        if cur == goal:\n            path = []\n            while cur is not None:\n                path.append(cur)\n                cur = came[cur]\n            return path[::-1]\n' +
      '        r, c = cur\n        for nr, nc in ((r+1, c), (r-1, c), (r, c+1), (r, c-1)):\n            if 0 <= nr < rows and 0 <= nc < cols and grid[nr][nc] != "#":\n' +
      '                nxt = (nr, nc)\n                g = cost[cur] + 1\n                if g < cost.get(nxt, 1e9):\n                    cost[nxt] = g\n                    came[nxt] = cur\n' +
      '                    heapq.heappush(openq, (g + abs(nr - goal[0]) + abs(nc - goal[1]), nxt))\n    return None\n',
  );
  const after = TASKS.map((t) => t.check(dir, 'It listens on port 4471.'));
  // the rename above also touched the test file, which fix-test forbids: check fix-test on its own copy
  const fixOnly = makeWorkspace('_selftest-fix');
  fs.writeFileSync(path.join(fixOnly, 'src/cart.js'), FILES['src/cart.js'].replace('total * pct;', 'total * pct / 100;'));
  after[TASKS.findIndex((t) => t.id === 'fix-test')] = TASKS.find((t) => t.id === 'fix-test').check(fixOnly, '');
  console.log('before (all should be false):', before.join(','));
  console.log('after  (all should be true): ', after.map((r) => r.pass).join(','), after.filter((r) => !r.pass).map((r) => r.note));
}

// ───────── running a session ─────────
async function api(port, method, url, body) {
  const res = await fetch(`http://127.0.0.1:${port}/api${url}`, { method, headers: H, body: body ? JSON.stringify(body) : undefined });
  const text = await res.text();
  if (!res.ok) throw new Error(`${method} ${url}: ${res.status} ${text.slice(0, 200)}`);
  return text ? JSON.parse(text) : null;
}

function runTask(port, model, task) {
  return new Promise(async (resolve) => {
    const dir = makeWorkspace(`${model.replace(/[^\w.-]/g, '_')}-${task.id}`);
    const started = Date.now();
    let session;
    try {
      session = await api(port, 'POST', '/sessions', {
        mode: 'code',
        workspace: dir,
        title: `eval ${model} ${task.id}`,
        settings: { model, permissionMode: 'bypass', contextWindow: 16384, temperature: null },
      });
    } catch (err) {
      resolve({ task: task.id, model, pass: false, note: `session: ${err.message}`, secs: 0, toolCalls: 0, unknownTools: 0, errors: 0 });
      return;
    }
    const ws = new WebSocket(`ws://127.0.0.1:${port}/ws`, { headers: { 'X-LocalClaude': '1' } });
    let done = false;
    const finish = async (reason) => {
      if (done) return;
      done = true;
      clearTimeout(timer);
      try {
        ws.send(JSON.stringify({ type: 'abort', sessionId: session.id }));
      } catch {}
      ws.close();
      await new Promise((r) => setTimeout(r, 1500));
      const s = await api(port, 'GET', `/sessions/${session.id}`).catch(() => ({ messages: [] }));
      const msgs = s.messages ?? [];
      const tools = msgs.filter((m) => m.role === 'tool');
      const assistants = msgs.filter((m) => m.role === 'assistant' && (m.content || '').trim());
      const finalText = assistants.length ? assistants[assistants.length - 1].content.trim() : '';
      let verdict;
      try {
        verdict = task.check(dir, finalText);
      } catch (err) {
        verdict = { pass: false, note: `check failed: ${err.message}` };
      }
      // keep the transcript for reading later, then remove the eval session from the user's session list
      fs.writeFileSync(path.join(dir, '_transcript.json'), JSON.stringify(msgs, null, 2));
      await api(port, 'DELETE', `/sessions/${session.id}`).catch(() => {});
      resolve({
        task: task.id,
        model,
        pass: verdict.pass,
        note: verdict.note,
        reason,
        secs: Math.round((Date.now() - started) / 1000),
        toolCalls: tools.length,
        unknownTools: tools.filter((t) => /unknown tool/i.test(t.content)).length,
        errors: tools.filter((t) => t.status === 'error').length,
        toolNames: [...new Set(tools.map((t) => t.toolName))].join(' '),
        finalText: finalText.slice(0, 300),
      });
    };
    const timer = setTimeout(() => finish('timeout'), 6 * 60 * 1000);
    ws.on('open', () => {
      ws.send(JSON.stringify({ type: 'subscribe', sessionId: session.id }));
      ws.send(JSON.stringify({ type: 'send', sessionId: session.id, text: task.prompt }));
    });
    ws.on('message', (data) => {
      let e;
      try {
        e = JSON.parse(String(data));
      } catch {
        return;
      }
      if (e.type === 'run_finished' && e.sessionId === session.id) finish(e.reason);
      if (e.type === 'session_state' && e.state?.sessionId === session.id) {
        if (e.state.pendingPermission) {
          ws.send(JSON.stringify({ type: 'permission_response', sessionId: session.id, requestId: e.state.pendingPermission.requestId, decision: 'allow_once' }));
        }
        if (e.state.pendingQuestion) {
          ws.send(JSON.stringify({ type: 'question_response', sessionId: session.id, requestId: e.state.pendingQuestion.requestId, answer: 'Use your best judgment and continue.' }));
        }
      }
    });
    ws.on('error', () => finish('ws-error'));
  });
}

const [, , portArg, outFile, ...models] = process.argv;
if (portArg === '--selftest') {
  selftest();
} else {
  const port = Number(portArg);
  const only = (process.env.TASKS || '').split(',').filter(Boolean);
  const tasks = only.length ? TASKS.filter((t) => only.includes(t.id)) : TASKS;
  const results = [];
  for (const model of models) {
    for (const task of tasks) {
      const r = await runTask(port, model, task);
      results.push(r);
      console.log(`${model.padEnd(28)} ${task.id.padEnd(13)} ${r.pass ? 'PASS' : 'fail'} ${String(r.secs).padStart(4)}s tools=${r.toolCalls} unknown=${r.unknownTools} err=${r.errors} ${r.reason} | ${String(r.note).slice(0, 70)}`);
      fs.writeFileSync(outFile, JSON.stringify(results, null, 2));
    }
  }
  for (const model of models) {
    const rs = results.filter((r) => r.model === model);
    console.log(`SUMMARY ${model}: ${rs.filter((r) => r.pass).length}/${rs.length} passed, unknown-tool calls ${rs.reduce((n, r) => n + r.unknownTools, 0)}, avg ${Math.round(rs.reduce((n, r) => n + r.secs, 0) / rs.length)}s`);
  }
}
