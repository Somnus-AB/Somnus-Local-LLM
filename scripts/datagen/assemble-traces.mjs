// Builds the specialist training sets from replayed agent traces only (no plain Q&A — it taught the models to answer
// without looking). Examples close to the Code-mode test tasks (scripts/eval-code-mode.mjs) are left out so the test
// stays fair.
//   node scripts/datagen/assemble-traces.mjs   → ~/.localclaude/training/traces/set-{coder,3d,gamedev}.jsonl
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';

const T = path.join(os.homedir(), '.localclaude', 'training', 'traces');
const A = path.join(os.homedir(), '.localclaude', 'training', 'authored');

const read = (f) =>
  fs.existsSync(f)
    ? fs
        .readFileSync(f, 'utf8')
        .split(/\r?\n/)
        .filter((l) => l.trim())
        .map((l) => JSON.parse(l))
    : [];
const userTask = (e) => e.messages.find((m) => m.role === 'user')?.content ?? '';
const isAgent = (e) => e.messages.some((m) => m.content.includes('<tool_call>'));

// the 9 test tasks: tower of cubes in Blender, a Y-spinner MonoBehaviour, astar.py find_path, and the six coding tasks
const NEAR_TEST = [
  /\btower\b/i,
  /\bspinner\b|rotat\w* .*\b(world )?y\b.*(degrees|speed)/i,
  /\bfind_path\b|astar\.py|A\*.*4-connected|4-connected.*A\*/i,
  /\bcalcTotal\b|hello-big-world|\bslugify\b/i,
  /\bwhich port\b|\bport\b.*\blisten|\blisten.*\bport\b/i,
  /\.js files directly inside|\bfiles\.txt\b/i,
];
const fair = (e) => !NEAR_TEST.some((re) => re.test(userTask(e)));

let seed = 4242;
const rnd = () => ((seed = (seed * 1103515245 + 12345) % 2147483648) / 2147483648);
const shuffle = (a) => {
  for (let i = a.length - 1; i > 0; i--) {
    const j = Math.floor(rnd() * (i + 1));
    [a[i], a[j]] = [a[j], a[i]];
  }
  return a;
};

const sets = {
  coder: ['code-py-rs', 'code-js', 'code-cs-cpp'],
  '3d': ['blender-model', 'blender-look', 'pipeline3d'],
  gamedev: ['unity', 'gamelogic'],
};
// earlier execution-verified agent traces (write_file → run_command → answer) that fit each set; capped so their
// one fixed template doesn't outweigh the new traces
const extra = {
  coder: [],
  '3d': shuffle(read(path.join(A, 'blender.verified.jsonl')).filter(isAgent)).slice(0, 80),
  gamedev: shuffle(read(path.join(A, 'gamelogic.verified.jsonl')).filter(isAgent)).slice(0, 80),
};

const summary = {};
for (const [name, dirs] of Object.entries(sets)) {
  const fresh = dirs.flatMap((d) => read(path.join(T, d, 'examples.jsonl')));
  const all = [...fresh, ...extra[name]];
  const kept = shuffle(all.filter(fair));
  fs.writeFileSync(path.join(T, `set-${name}.jsonl`), kept.map((e) => JSON.stringify(e)).join('\n') + '\n');
  summary[name] = { fresh: fresh.length, earlier: extra[name].length, droppedNearTest: all.length - kept.length, total: kept.length };
}
console.log(JSON.stringify(summary, null, 1));
