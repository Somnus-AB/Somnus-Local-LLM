/**
 * Verifies authored training data by executing it, then builds Somnus chat examples from what passed.
 *
 *   npx tsx scripts/datagen/verify-build.ts blender <tasks.jsonl> <out.jsonl>   # runs every script in Blender headless
 *   npx tsx scripts/datagen/verify-build.ts unity   <tasks.jsonl> <out.jsonl>   # compiles every C# file against Unity's DLLs
 *   npx tsx scripts/datagen/verify-build.ts python  <tasks.jsonl> <out.jsonl>   # runs every program with Python 3.11
 *   npx tsx scripts/datagen/verify-build.ts qa      <qa.jsonl>    <out.jsonl>   # validates hand-written conversations
 *
 * Executed tasks become two examples each: a plain answer (explanation + code + the real output) and an agent trace
 * in the Somnus/Qwen native tool format (write_file → run_command → final answer) whose tool results are the REAL
 * captured output. Failures are dropped and listed in <out>.failures.json.
 */
import { spawn } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import type { ChatExample } from '../../src/shared/protocol';
import { exampleSystem, nativeToolCall, nativeToolResponse, redactSecrets, trimMiddle } from '../../src/server/training/claudeImport';
import { validateChatExample } from '../../src/server/training/datasets';

// Tool locations: override with environment variables on machines where they differ.
const BLENDER = process.env.SOMNUS_BLENDER ?? 'C:\\Program Files\\Blender Foundation\\Blender 5.1\\blender.exe';
const UNITY_DATA = process.env.SOMNUS_UNITY_DATA ?? 'C:\\Program Files\\Unity\\Hub\\Editor\\6000.1.0f1\\Editor\\Data';
const CSC = process.env.SOMNUS_CSC ?? 'C:\\Program Files\\dotnet\\sdk\\9.0.315\\Roslyn\\bincore\\csc.dll';
const PYTHON = process.env.SOMNUS_PYTHON ?? 'python';

interface Task {
  id: string;
  task: string;
  script?: string;
  code?: string;
  explanation?: string;
}

interface RunResult {
  code: number | null;
  out: string;
  timedOut: boolean;
}

function run(file: string, args: string[], cwd: string, timeoutMs: number): Promise<RunResult> {
  return new Promise((resolve) => {
    const child = spawn(file, args, { cwd, windowsHide: true });
    let out = '';
    child.stdout.on('data', (d) => (out += d));
    child.stderr.on('data', (d) => (out += d));
    let timedOut = false;
    const timer = setTimeout(() => {
      timedOut = true;
      child.kill();
    }, timeoutMs);
    child.on('close', (code) => {
      clearTimeout(timer);
      resolve({ code, out, timedOut });
    });
    child.on('error', (err) => {
      clearTimeout(timer);
      resolve({ code: -1, out: String(err), timedOut: false });
    });
  });
}

async function mapLimit<T, R>(items: T[], limit: number, fn: (item: T, i: number) => Promise<R>): Promise<R[]> {
  const results: R[] = new Array(items.length);
  let next = 0;
  await Promise.all(
    Array.from({ length: Math.min(limit, items.length) }, async () => {
      for (;;) {
        const i = next++;
        if (i >= items.length) return;
        results[i] = await fn(items[i], i);
      }
    }),
  );
  return results;
}

function readJsonl<T>(file: string): T[] {
  return fs
    .readFileSync(file, 'utf8')
    .split(/\r?\n/)
    .filter((l) => l.trim())
    .flatMap((l) => {
      try {
        return [JSON.parse(l) as T];
      } catch {
        return [];
      }
    });
}

/** What Somnus's run_command returns: "Exit code: N\n\n<output>" (long output trimmed). */
function commandResult(code: number, out: string): string {
  const cleaned = out.replace(/\r/g, '').replace(/\n{3,}/g, '\n\n').trim();
  return `Exit code: ${code}\n\n${trimMiddle(cleaned || '(no output)', 1500)}`;
}

function resultLine(out: string): string | null {
  const m = /^RESULT:.*$/m.exec(out);
  return m ? m[0].trim() : null;
}

function slug(task: Task, ext: string): string {
  return `${task.id.replace(/[^\w-]/g, '_')}${ext}`;
}

function lineCount(text: string): number {
  return text.split('\n').length;
}

// ───────── example builders ─────────

function plainExample(task: Task, lang: string, code: string, runHint: string | null, output: string | null): ChatExample {
  const parts = [task.explanation?.trim() || '', `\`\`\`${lang}\n${code.trim()}\n\`\`\``];
  if (runHint) parts.push(runHint);
  if (output) parts.push(`Output:\n\`\`\`\n${output}\n\`\`\``);
  return { messages: [{ role: 'user', content: task.task.trim() }, { role: 'assistant', content: parts.filter(Boolean).join('\n\n') }] };
}

function agentExample(opts: {
  task: Task;
  cwd: string;
  file: string;
  content: string;
  command: string;
  shell: 'powershell' | 'bash';
  result: string;
  intro: string;
  final: string;
}): ChatExample {
  const write = nativeToolCall({ name: 'write_file', arguments: { path: opts.file, content: opts.content } });
  const runCall = nativeToolCall({ name: 'run_command', arguments: { command: opts.command, shell: opts.shell } });
  return {
    messages: [
      { role: 'system', content: exampleSystem(opts.cwd) },
      { role: 'user', content: opts.task.task.trim() },
      { role: 'assistant', content: `${opts.intro}\n${write}` },
      { role: 'user', content: nativeToolResponse(`Created ${opts.file} (${lineCount(opts.content)} lines)`) },
      { role: 'assistant', content: runCall },
      { role: 'user', content: nativeToolResponse(opts.result) },
      { role: 'assistant', content: opts.final },
    ],
  };
}

// ───────── modes ─────────

async function blender(tasks: Task[]) {
  const work = fs.mkdtempSync(path.join(os.tmpdir(), 'verify-blender-'));
  return mapLimit(tasks, 3, async (t) => {
    if (!t.script) return { t, ok: false, why: 'no script' };
    const dir = path.join(work, t.id);
    fs.mkdirSync(dir, { recursive: true });
    const file = slug(t, '.py');
    fs.writeFileSync(path.join(dir, file), t.script);
    const r = await run(BLENDER, ['-b', '--factory-startup', '--python-exit-code', '1', '--python', file], dir, 90_000);
    const result = resultLine(r.out);
    const ok = r.code === 0 && !r.timedOut && result !== null && !/Traceback \(most recent call last\)/.test(r.out);
    return { t, ok, why: ok ? '' : r.timedOut ? 'timeout' : (/^\w*Error.*$/m.exec(r.out)?.[0] ?? `exit ${r.code}${result ? '' : ', no RESULT line'}`), out: r.out, result, file };
  });
}

async function unity(tasks: Task[]) {
  const work = fs.mkdtempSync(path.join(os.tmpdir(), 'verify-unity-'));
  const managed = path.join(UNITY_DATA, 'Managed');
  const refs = [
    ...fs.readdirSync(path.join(managed, 'UnityEngine')).filter((f) => f.endsWith('.dll')).map((f) => path.join(managed, 'UnityEngine', f)),
    // UnityEditor.dll duplicates the types of Managed/UnityEngine/UnityEditor.*Module.dll — reference only the modules
    path.join(UNITY_DATA, 'NetStandard', 'ref', '2.1.0', 'netstandard.dll'),
  ].map((f) => `-r:${f}`);
  return mapLimit(tasks, 4, async (t) => {
    if (!t.code) return { t, ok: false, why: 'no code' };
    const dir = path.join(work, t.id);
    fs.mkdirSync(dir, { recursive: true });
    const file = path.join(dir, slug(t, '.cs'));
    fs.writeFileSync(file, t.code);
    const r = await run('dotnet', [CSC, '-nologo', '-noconfig', '-nostdlib', '-langversion:9.0', '-nowarn:CS0414,CS0649,CS0169', '-t:library', `-out:${file}.dll`, ...refs, file], dir, 60_000);
    const ok = r.code === 0;
    return { t, ok, why: ok ? '' : (/error CS\d+:.*$/m.exec(r.out)?.[0] ?? `exit ${r.code}`).slice(0, 300) };
  });
}

async function python(tasks: Task[]) {
  const work = fs.mkdtempSync(path.join(os.tmpdir(), 'verify-python-'));
  return mapLimit(tasks, 6, async (t) => {
    if (!t.code) return { t, ok: false, why: 'no code' };
    const dir = path.join(work, t.id);
    fs.mkdirSync(dir, { recursive: true });
    const file = slug(t, '.py');
    fs.writeFileSync(path.join(dir, file), t.code);
    const r = await run(PYTHON, ['-I', file], dir, 20_000);
    const result = resultLine(r.out);
    const ok = r.code === 0 && !r.timedOut && result !== null;
    return { t, ok, why: ok ? '' : r.timedOut ? 'timeout' : (/^\w*Error.*$/m.exec(r.out)?.[0] ?? `exit ${r.code}`), out: r.out, result, file };
  });
}

// ───────── main ─────────

const [mode, input, output] = process.argv.slice(2);
if (!mode || !input || !output) {
  console.error('usage: verify-build.ts <blender|unity|python|qa> <in.jsonl> <out.jsonl>');
  process.exit(2);
}

const examples: ChatExample[] = [];
const failures: { id: string; why: string }[] = [];

if (mode === 'qa') {
  for (const row of readJsonl<unknown>(input)) {
    const v = validateChatExample(row);
    if (typeof v === 'string') failures.push({ id: '?', why: v });
    else examples.push(v);
  }
} else {
  const tasks = readJsonl<Task>(input).filter((t) => t && t.id && t.task);
  if (mode === 'blender') {
    for (const r of await blender(tasks)) {
      if (!r.ok || !('out' in r)) {
        failures.push({ id: r.t.id, why: r.why });
        continue;
      }
      const cmd = `& "${BLENDER}" -b --factory-startup --python-exit-code 1 --python ${r.file}`;
      const hint = `Run it headless from PowerShell:\n\`\`\`powershell\n${cmd}\n\`\`\``;
      examples.push(plainExample(r.t, 'python', r.t.script!, hint, r.result!));
      examples.push(
        agentExample({
          task: r.t,
          cwd: 'C:\\Users\\you\\BlenderJobs',
          file: r.file!,
          content: r.t.script!,
          command: cmd,
          shell: 'powershell',
          result: commandResult(0, r.out!),
          intro: "I'll write the script, then run it in Blender in background mode so we see real output.",
          final: `Done — Blender ran it without errors: \`${r.result}\`\n\n${r.t.explanation?.trim() ?? ''}`.trim(),
        }),
      );
    }
  } else if (mode === 'unity') {
    for (const r of await unity(tasks)) {
      if (!r.ok) {
        failures.push({ id: r.t.id, why: r.why });
        continue;
      }
      examples.push(plainExample(r.t, 'csharp', r.t.code!, null, null));
    }
  } else if (mode === 'python') {
    for (const r of await python(tasks)) {
      if (!r.ok || !('out' in r)) {
        failures.push({ id: r.t.id, why: r.why });
        continue;
      }
      const cmd = `python ${r.file}`;
      examples.push(plainExample(r.t, 'python', r.t.code!, null, r.result!));
      examples.push(
        agentExample({
          task: r.t,
          cwd: 'C:\\Users\\you\\GameLogic',
          file: r.file!,
          content: r.t.code!,
          command: cmd,
          shell: 'powershell',
          result: commandResult(0, r.out!),
          intro: "I'll implement it with a small self-test, then run it to check the numbers.",
          final: `It works — the self-test passed: \`${r.result}\`\n\n${r.t.explanation?.trim() ?? ''}`.trim(),
        }),
      );
    }
  } else {
    console.error(`unknown mode ${mode}`);
    process.exit(2);
  }
}

// redact anything secret-looking and keep only valid examples
const valid = examples.flatMap((e) => {
  const scrubbed = { messages: e.messages.map((m) => ({ ...m, content: redactSecrets(m.content).text })) };
  const v = validateChatExample(scrubbed);
  return typeof v === 'string' ? [] : [v];
});
fs.writeFileSync(output, valid.map((e) => JSON.stringify(e)).join('\n') + (valid.length ? '\n' : ''));
fs.writeFileSync(`${output}.failures.json`, JSON.stringify(failures, null, 2));
console.log(JSON.stringify({ mode, input: path.basename(input), examples: valid.length, failed: failures.length, topFailures: failures.slice(0, 6) }));
