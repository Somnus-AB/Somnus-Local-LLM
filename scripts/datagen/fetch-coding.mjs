// Coding training data from public Hugging Face datasets → chat JSONL for a Somnus Train dataset.
//   node scripts/datagen/fetch-coding.mjs <out.jsonl>
// Sources (permissive licenses): Magicoder-OSS-Instruct-75K (MIT; per-language problem/solution),
// Magicoder-Evol-Instruct-110K (Apache-2.0; general code instructions), react-code-instructions (MIT; React/TS apps).
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import readline from 'node:readline';

const out = process.argv[2] ?? path.join(os.homedir(), '.localclaude', 'training', 'authored', 'coding_public.jsonl');
const cache = path.join(os.homedir(), '.localclaude', 'training', 'hf-raw');
fs.mkdirSync(cache, { recursive: true });

/** Per-language caps for Magicoder OSS-Instruct (the user's languages). */
const LANG_CAPS = { python: 1300, typescript: 1000, rust: 1000, csharp: 1000, cpp: 1000, shell: 250 };
const EVOL_COUNT = 1500;
const REACT_COUNT = 700;
const MAX_ANSWER = 7000;

const rng = (() => {
  let s = 1234567;
  return () => ((s = (s * 1103515245 + 12345) % 2147483648) / 2147483648);
})();

async function download(url, file) {
  if (fs.existsSync(file) && fs.statSync(file).size > 0) return file;
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${url}: HTTP ${res.status}`);
  const tmp = `${file}.part`;
  const w = fs.createWriteStream(tmp);
  const reader = res.body.getReader();
  let bytes = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    bytes += value.length;
    if (!w.write(value)) await new Promise((r) => w.once('drain', r));
  }
  await new Promise((r) => w.end(r));
  fs.renameSync(tmp, file);
  console.error(`downloaded ${path.basename(file)} (${(bytes / 1e6).toFixed(0)} MB)`);
  return file;
}

async function rows(dataset, offset, length) {
  for (let attempt = 0; attempt < 4; attempt++) {
    const res = await fetch(`https://datasets-server.huggingface.co/rows?dataset=${encodeURIComponent(dataset)}&config=default&split=train&offset=${offset}&length=${length}`);
    if (res.ok) return (await res.json()).rows.map((r) => r.row);
    await new Promise((r) => setTimeout(r, 2000 * (attempt + 1)));
  }
  throw new Error(`${dataset} rows ${offset}: failed`);
}

const examples = [];
const seen = new Set();
function add(user, assistant, tag) {
  user = String(user ?? '').trim();
  assistant = String(assistant ?? '').trim();
  if (!user || !assistant || assistant.length > MAX_ANSWER || user.length > 6000) return false;
  const key = user.slice(0, 200);
  if (seen.has(key)) return false;
  seen.add(key);
  examples.push({ messages: [{ role: 'user', content: user }, { role: 'assistant', content: assistant }], _tag: tag });
  return true;
}

// 1) Magicoder OSS-Instruct: stream the JSONL, reservoir-sample per language
const magi = await download(
  'https://huggingface.co/datasets/ise-uiuc/Magicoder-OSS-Instruct-75K/resolve/main/data-oss_instruct-decontaminated.jsonl',
  path.join(cache, 'magicoder-oss.jsonl'),
);
const pools = Object.fromEntries(Object.keys(LANG_CAPS).map((l) => [l, []]));
const counts = Object.fromEntries(Object.keys(LANG_CAPS).map((l) => [l, 0]));
const rl = readline.createInterface({ input: fs.createReadStream(magi, 'utf8'), crlfDelay: Infinity });
for await (const line of rl) {
  if (!line.trim()) continue;
  let r;
  try {
    r = JSON.parse(line);
  } catch {
    continue;
  }
  const cap = LANG_CAPS[r.lang];
  if (!cap || !r.problem || !r.solution || r.solution.length > MAX_ANSWER) continue;
  const n = ++counts[r.lang];
  const pool = pools[r.lang];
  if (pool.length < cap) pool.push(r);
  else {
    const j = Math.floor(rng() * n);
    if (j < cap) pool[j] = r;
  }
}
for (const [lang, pool] of Object.entries(pools)) {
  let k = 0;
  for (const r of pool) if (add(r.problem, r.solution, `magicoder-${lang}`)) k++;
  console.error(`magicoder ${lang}: ${k}`);
}

// 2) Evol-Instruct: random windows through the rows API
{
  const total = 111183;
  let k = 0;
  while (k < EVOL_COUNT) {
    const offset = Math.floor(rng() * (total - 100));
    for (const r of await rows('ise-uiuc/Magicoder-Evol-Instruct-110K', offset, 100)) {
      if (k >= EVOL_COUNT) break;
      if (add(r.instruction, r.response, 'evol')) k++;
    }
  }
  console.error(`evol: ${k}`);
}

// 3) React apps: keep the user request and answer, replace the 5 KB system prompt by one line
{
  const total = 74428;
  let k = 0;
  let tries = 0;
  while (k < REACT_COUNT && tries < 80) {
    tries++;
    const offset = Math.floor(rng() * (total - 100));
    for (const r of await rows('cfahlgren1/react-code-instructions', offset, 100)) {
      if (k >= REACT_COUNT) break;
      const m = r.messages ?? [];
      const user = m.find((x) => x.role === 'user')?.content;
      const asst = m.find((x) => x.role === 'assistant')?.content;
      if (!user || !asst) continue;
      const before = examples.length;
      if (add(`Build this as a single React + TypeScript + Tailwind component (App.tsx):\n\n${user}`, asst, 'react')) {
        examples[before].messages.unshift({ role: 'system', content: 'You are an expert React, TypeScript and Tailwind CSS developer. Answer with one complete App.tsx.' });
        k++;
      }
    }
  }
  console.error(`react: ${k}`);
}

// shuffle and write
for (let i = examples.length - 1; i > 0; i--) {
  const j = Math.floor(rng() * (i + 1));
  [examples[i], examples[j]] = [examples[j], examples[i]];
}
fs.mkdirSync(path.dirname(out), { recursive: true });
fs.writeFileSync(out, examples.map(({ _tag, ...e }) => JSON.stringify(e)).join('\n') + '\n');
const tags = examples.reduce((t, e) => ((t[e._tag.split('-')[0]] = (t[e._tag.split('-')[0]] ?? 0) + 1), t), {});
console.log(JSON.stringify({ out, examples: examples.length, bySource: tags }));
