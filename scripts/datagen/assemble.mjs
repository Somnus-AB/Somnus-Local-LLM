// Builds the three specialist training mixes from verified/authored files + public data + Claude traces.
//   node scripts/datagen/assemble.mjs            → ~/.localclaude/training/authored/mix-{coder,3d,gamedev}.jsonl
// Inputs in ~/.localclaude/training/authored/: coding_public.jsonl, blender.verified.jsonl, unity.verified.jsonl,
// gamelogic.verified.jsonl, pipeline3d.verified.jsonl, unreal.verified.jsonl (+ houdini_vex.jsonl, fetched here).
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';

const A = path.join(os.homedir(), '.localclaude', 'training', 'authored');
const TRACES = path.join(os.homedir(), '.localclaude', 'training', 'datasets', process.env.TRACES_DS ?? 'ds_22c82419f16e', 'examples.jsonl');

let seed = 98765;
const rnd = () => ((seed = (seed * 1103515245 + 12345) % 2147483648) / 2147483648);
const shuffle = (a) => {
  for (let i = a.length - 1; i > 0; i--) {
    const j = Math.floor(rnd() * (i + 1));
    [a[i], a[j]] = [a[j], a[i]];
  }
  return a;
};
const read = (f) =>
  fs.existsSync(f)
    ? fs
        .readFileSync(f, 'utf8')
        .split(/\r?\n/)
        .filter((l) => l.trim())
        .map((l) => JSON.parse(l))
    : [];
const text = (e) => e.messages.map((m) => m.content).join('\n');

async function rows(dataset, offset, length) {
  for (let attempt = 0; attempt < 4; attempt++) {
    const res = await fetch(`https://datasets-server.huggingface.co/rows?dataset=${encodeURIComponent(dataset)}&config=default&split=train&offset=${offset}&length=${length}`);
    if (res.ok) return (await res.json()).rows.map((r) => r.row);
    await new Promise((r) => setTimeout(r, 2000 * (attempt + 1)));
  }
  throw new Error(`${dataset} rows ${offset}: failed`);
}

/** HoudiniVexBench (Apache-2.0): shader-from-spec, completions, explanations and short VEX snippets. */
async function houdini() {
  const file = path.join(A, 'houdini_vex.jsonl');
  if (fs.existsSync(file)) return read(file);
  const out = [];
  const seenPrompt = new Set();
  const add = (user, assistant) => {
    user = String(user ?? '').trim();
    assistant = String(assistant ?? '').trim();
    if (!user || !assistant || assistant.length > 6000 || seenPrompt.has(user)) return;
    seenPrompt.add(user);
    out.push({ messages: [{ role: 'user', content: user }, { role: 'assistant', content: assistant }] });
  };
  // the first ~620 rows hold the shader tasks (doc_to_code, code_completion, code_explanation)
  for (let off = 0; off < 700; off += 100) {
    for (const r of await rows('ashok969/HoudiniVexBench', off, 100)) {
      if (r.task_type === 'doc_to_code' && r.reference_code) add(r.prompt, `\`\`\`vex\n${r.reference_code.trim()}\n\`\`\``);
      else if (r.task_type === 'code_completion' && r.target) add(r.prompt, `\`\`\`vex\n${String(r.target).trim()}\n\`\`\``);
      else if (r.task_type === 'code_explanation' && r.target) add(r.prompt, String(r.target));
    }
  }
  // short code_generation snippets: "<ask>\n\n<think>hint</think>" → user ask, assistant hint + code
  let k = 0;
  while (k < 450) {
    const offset = 700 + Math.floor(rnd() * 13000);
    for (const r of await rows('ashok969/HoudiniVexBench', offset, 50)) {
      if (r.task_type !== 'code_generation' || !r.target) continue;
      const m = /^([\s\S]*?)<think>([\s\S]*?)<\/think>/.exec(r.prompt);
      const ask = (m ? m[1] : r.prompt).trim();
      const hint = m ? m[2].trim() : '';
      const before = out.length;
      add(`In Houdini VEX: ${ask.replace(/\.$/, '')}.`, `${hint ? `${hint}\n\n` : ''}\`\`\`vex\n${String(r.target).trim()}\n\`\`\``);
      if (out.length > before) k++;
      if (k >= 450) break;
    }
  }
  fs.writeFileSync(file, out.map((e) => JSON.stringify(e)).join('\n') + '\n');
  return out;
}

const traces = shuffle(read(TRACES));
// The Claude-trace windows that continue a long task ("[Progress so far]") taught v2 to keep investigating instead
// of acting (it re-read files and repeated commands in the Code-mode test). Prefer complete episodes, then the
// first window of a task, and use few continuations.
const firstUser = (e) => e.messages.find((m) => m.role === 'user')?.content ?? '';
const isContinuation = (e) => /\[Progress so far/.test(firstUser(e));
const endsDone = (e) => !e.messages[e.messages.length - 1].content.includes('<tool_call>');
const tracesComplete = traces.filter((e) => !isContinuation(e) && endsDone(e));
const tracesFirst = traces.filter((e) => !isContinuation(e) && !endsDone(e));
const tracesCont = traces.filter(isContinuation);
const domainFirst = (re, n, pool = [...tracesComplete, ...tracesFirst]) => {
  const hits = pool.filter((e) => re.test(text(e)));
  const rest = pool.filter((e) => !re.test(text(e)));
  return [...hits, ...rest].slice(0, n);
};
const coding = read(path.join(A, 'coding_public.jsonl'));
const byLang = (re) => coding.filter((e) => re.test(e.messages[e.messages.length - 1].content));
const blender = read(path.join(A, 'blender.verified.jsonl'));
const unity = read(path.join(A, 'unity.verified.jsonl'));
const gamelogic = read(path.join(A, 'gamelogic.verified.jsonl'));
const pipeline = read(path.join(A, 'pipeline3d.verified.jsonl'));
const unreal = read(path.join(A, 'unreal.verified.jsonl'));
const vex = await houdini();

const mixes = {
  coder: [...tracesComplete, ...tracesFirst.slice(0, 1200), ...tracesCont.slice(0, 600), ...gamelogic, ...coding],
  '3d': [
    ...domainFirst(/blender|bpy|houdini|hython|\.fbx|gltf|unreal|unity|mesh|uv\b/i, 900),
    ...blender,
    ...blender, // verified Blender work counts double
    ...pipeline,
    ...pipeline,
    ...vex,
    ...shuffle(byLang(/```python/)).slice(0, 250),
  ],
  gamedev: [
    ...domainFirst(/unity|unreal|game|player|enemy|godot|\.cs\b|monobehaviour/i, 900),
    ...unity,
    ...unity,
    ...gamelogic,
    ...unreal,
    ...unreal,
    ...shuffle(byLang(/```(csharp|cs|c#)\b/i)).slice(0, 450),
    ...shuffle(byLang(/```(cpp|c\+\+)\b/i)).slice(0, 350),
    ...pipeline.filter((e) => /unity|unreal/i.test(text(e))),
  ],
};

const summary = {};
for (const [name, list] of Object.entries(mixes)) {
  const mixed = shuffle(list.slice());
  fs.writeFileSync(path.join(A, `mix-${name}.jsonl`), mixed.map((e) => JSON.stringify(e)).join('\n') + '\n');
  summary[name] = mixed.length;
}
console.log(
  JSON.stringify({
    sources: { traces: traces.length, tracesComplete: tracesComplete.length, tracesFirst: tracesFirst.length, tracesCont: tracesCont.length, coding: coding.length, blender: blender.length, unity: unity.length, gamelogic: gamelogic.length, pipeline: pipeline.length, unreal: unreal.length, vex: vex.length },
    mixes: summary,
  }),
);
