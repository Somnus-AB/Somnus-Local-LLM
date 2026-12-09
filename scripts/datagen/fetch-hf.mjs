// Downloads complete Hugging Face datasets (their parquet export) into ~/.localclaude/training/hf-raw/<owner>__<name>/.
//   node scripts/datagen/fetch-hf.mjs --dry                 # list sizes only
//   node scripts/datagen/fetch-hf.mjs [name-filter]         # download (resumes: finished files are skipped)
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';

const RAW = path.join(os.homedir(), '.localclaude', 'training', 'hf-raw');

/** dataset → which parquet configs/splits to take (null = all) */
export const DATASETS = {
  // coding (instruction data used to train open code models, + real agent trajectories)
  'OpenCoder-LLM/opc-sft-stage1': null,
  'OpenCoder-LLM/opc-sft-stage2': null,
  'nvidia/OpenCodeInstruct': null,
  'ise-uiuc/Magicoder-OSS-Instruct-75K': null,
  'ise-uiuc/Magicoder-Evol-Instruct-110K': null,
  'm-a-p/CodeFeedback-Filtered-Instruction': null,
  'bigcode/self-oss-instruct-sc2-exec-filter-50k': null,
  'cfahlgren1/react-code-instructions': null,
  'glaiveai/glaive-code-assistant-v3': null,
  'TokenBender/code_instructions_122k_alpaca_style': null,
  'ysr/rust_instruction_dataset': null,
  'Neloy262/rust_instruction_dataset': null,
  'ysr/rust-self-instruct': null,
  'MehdiFe/csharp-instruction-Dataset': null,
  'leo009/cpp-code-instructions': null,
  'nebius/SWE-agent-trajectories': null,
  'SWE-bench/SWE-smith-trajectories': ['default/tool'],
  // 3D
  '3dcodeverse/3dcodeverse-2m': ['default/text'],
  'mlfoundations-dev/stackexchange_blender': null,
  'ashok969/HoudiniVexBench': null,
  // game dev
  'mlfoundations-dev/stackexchange_gamedev': null,
  '0xRavenBlack/godot-gamedev-instruct': null,
  'theprint/gamedev_alpaca': null,
};

async function files(dataset, want) {
  const res = await fetch(`https://huggingface.co/api/datasets/${dataset}/parquet`);
  if (!res.ok) throw new Error(`${dataset}: parquet list HTTP ${res.status}`);
  const tree = await res.json();
  const out = [];
  for (const [cfg, splits] of Object.entries(tree))
    for (const [split, urls] of Object.entries(splits))
      if (!want || want.includes(`${cfg}/${split}`)) urls.forEach((url, i) => out.push({ url, name: `${cfg}-${split}-${String(i).padStart(4, '0')}.parquet` }));
  for (const f of out) {
    const h = await fetch(f.url, { method: 'HEAD', redirect: 'follow' });
    f.size = Number(h.headers.get('content-length') || 0);
  }
  return out;
}

async function download(url, file) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${url}: HTTP ${res.status}`);
  const tmp = `${file}.part`;
  const w = fs.createWriteStream(tmp);
  const reader = res.body.getReader();
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    if (!w.write(value)) await new Promise((r) => w.once('drain', r));
  }
  await new Promise((r) => w.end(r));
  fs.renameSync(tmp, file);
}

if (process.argv[1] && import.meta.url.endsWith(path.basename(process.argv[1]))) {
  const dry = process.argv.includes('--dry');
  const filter = process.argv.slice(2).find((a) => !a.startsWith('--'));
  let total = 0;
  for (const [dataset, want] of Object.entries(DATASETS)) {
    if (filter && !dataset.includes(filter)) continue;
    const list = await files(dataset, want);
    const size = list.reduce((a, f) => a + f.size, 0);
    total += size;
    console.log(`${dataset.padEnd(48)} ${String(list.length).padStart(3)} files ${(size / 1e9).toFixed(2).padStart(7)} GB`);
    if (dry) continue;
    const dir = path.join(RAW, dataset.replace('/', '__'));
    fs.mkdirSync(dir, { recursive: true });
    for (const f of list) {
      const file = path.join(dir, f.name);
      if (fs.existsSync(file) && fs.statSync(file).size === f.size) continue;
      await download(f.url, file);
    }
    console.log(`  done → ${dir}`);
  }
  console.log(`total ${(total / 1e9).toFixed(2)} GB`);
}
