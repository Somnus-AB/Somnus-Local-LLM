/**
 * Replays authored agent traces with Somnus's REAL tools and turns the ones that behave as written into training
 * examples (Qwen-native tool format, every tool result is the real output).
 *
 *   npx tsx scripts/datagen/replay-traces.ts <traces.jsonl> <out.jsonl> [--concurrency N]
 *
 * A trace (one JSON object per line):
 *   {
 *     "id": "bl-007",
 *     "project": "C:\\Users\\you\\Projects\\castle",          // folder shown to the model (replay runs in a temp dir)
 *     "files": { "src/app.js": "..." },                          // project state before the task
 *     "node_modules": true,                                     // link LocalClaude's node_modules (vitest, typescript, react)
 *     "task": "user request",
 *     "steps": [                                                 // [] = a direct answer, no tools
 *       { "think": "why", "say": "optional visible text", "tool": "read_file", "args": { "path": "src/app.js" } },
 *       { "tool": "run_command", "args": { "command": "npx vitest run", "shell": "powershell" }, "expect": "fail" }
 *     ],
 *     "final": "answer after the last tool result",
 *     "check": { "command": "python -I check.py", "shell": "powershell" },  // hidden: must exit 0 after the steps
 *     "check_files": { "check.py": "..." }                                    // hidden helper files for the check
 *   }
 *
 * Rules: run_command steps must exit 0 unless "expect": "fail" (then they must fail — real errors to recover from);
 * other tools must succeed unless "expect": "fail". A trace that breaks a rule is dropped (see <out>.failures.json).
 */
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import type { ChatExample, GlobalSettings, TodoItem } from '../../src/shared/protocol';
import { exampleSystem, nativeToolCall, nativeToolResponse, redactSecrets, trimMiddle } from '../../src/server/training/claudeImport';
import { validateChatExample } from '../../src/server/training/datasets';
import { getTool } from '../../src/server/tools/index';
import type { ToolContext } from '../../src/server/tools/types';
import { defaultSettings } from '../../src/server/config';
import { toolOutputCap, truncationFooter } from '../../src/server/agent/loop';

const REPO = process.cwd(); // run from the LocalClaude repo root
const ALLOWED_TOOLS = new Set(['read_file', 'write_file', 'edit_file', 'glob', 'grep', 'list_directory', 'run_command', 'todo_write']);
const OUTPUT_CAP = toolOutputCap(16384);

interface Step {
  think?: string;
  say?: string;
  tool: string;
  args: Record<string, unknown>;
  expect?: 'pass' | 'fail';
}

interface Trace {
  id: string;
  project?: string;
  files?: Record<string, string>;
  node_modules?: boolean;
  task: string;
  steps: Step[];
  final: string;
  final_think?: string;
  check?: { command: string; shell?: string };
  check_files?: Record<string, string>;
}

function readJsonl(file: string): unknown[] {
  return fs
    .readFileSync(file, 'utf8')
    .split(/\r?\n/)
    .filter((l) => l.trim())
    .flatMap((l) => {
      try {
        return [JSON.parse(l)];
      } catch {
        return [];
      }
    });
}

async function mapLimit<T, R>(items: T[], limit: number, fn: (item: T) => Promise<R>): Promise<R[]> {
  const results: R[] = new Array(items.length);
  let next = 0;
  await Promise.all(
    Array.from({ length: Math.min(limit, items.length) }, async () => {
      for (;;) {
        const i = next++;
        if (i >= items.length) return;
        results[i] = await fn(items[i]);
      }
    }),
  );
  return results;
}

const escapeRe = (s: string) => s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');

/** Replace every spelling of `from` (\ or /, any case) with `to`. */
function swapPath(text: string, from: string, to: string): string {
  const variants = [from, from.replace(/\\/g, '/'), from.replace(/\\/g, '\\\\')];
  let out = text;
  for (const v of variants) out = out.replace(new RegExp(escapeRe(v), 'gi'), v.includes('/') ? to.replace(/\\/g, '/') : to);
  return out;
}

function exitCode(content: string): number | null {
  const m = /^Exit code: (-?\d+)/m.exec(content);
  return m ? Number(m[1]) : null;
}

function ctxFor(workspace: string, settings: GlobalSettings): ToolContext {
  return {
    sessionId: 'replay',
    workspace,
    signal: new AbortController().signal,
    settings,
    onOutput() {},
    askUser: async () => '',
    setTodos(_t: TodoItem[]) {},
    maxOutputChars: OUTPUT_CAP,
  };
}

function capOutput(tool: string, text: string): string {
  const t = text && text.length ? text : '(no output)';
  if (t.length <= OUTPUT_CAP) return t;
  const room = Math.max(1, OUTPUT_CAP - truncationFooter(tool, t.length, OUTPUT_CAP).length);
  const kept = trimMiddle(t, room);
  return kept + truncationFooter(tool, t.length, kept.length);
}

function assistantTurn(think: string | undefined, say: string | undefined, call: string | null): string {
  const parts = [think?.trim() ? `<think>\n${think.trim()}\n</think>\n\n` : '', say?.trim() ? `${say.trim()}\n` : '', call ?? ''];
  return parts.join('').trim();
}

async function replay(t: Trace, root: string, settings: GlobalSettings): Promise<{ ok: true; example: ChatExample } | { ok: false; why: string }> {
  if (!t.id || !t.task || !Array.isArray(t.steps) || !t.final) return { ok: false, why: 'missing id/task/steps/final' };
  if (t.project && !/^[A-Z]:\\[^\t\n]+$/.test(t.project)) return { ok: false, why: `bad project path ${JSON.stringify(t.project)}` };
  const dir = path.join(root, t.id.replace(/[^\w-]/g, '_'));
  fs.rmSync(dir, { recursive: true, force: true });
  fs.mkdirSync(dir, { recursive: true });
  for (const [rel, content] of Object.entries(t.files ?? {})) {
    const abs = path.join(dir, rel);
    fs.mkdirSync(path.dirname(abs), { recursive: true });
    fs.writeFileSync(abs, content);
  }
  if (t.node_modules) fs.symlinkSync(path.join(REPO, 'node_modules'), path.join(dir, 'node_modules'), 'junction');
  const project = t.project?.trim() || 'C:\\Users\\you\\Projects\\demo';
  const ctx = ctxFor(dir, settings);

  const messages: ChatExample['messages'] = [
    { role: 'system', content: exampleSystem(project) },
    { role: 'user', content: t.task.trim() },
  ];
  for (const [i, s] of t.steps.entries()) {
    const tool = getTool(s.tool);
    if (!tool || !ALLOWED_TOOLS.has(s.tool)) return { ok: false, why: `step ${i}: tool ${s.tool} not allowed` };
    // the model sees the fake project path; the replay runs in the temp dir
    const realArgs = JSON.parse(swapPath(JSON.stringify(s.args ?? {}), project, dir.replace(/\\/g, '\\\\')));
    let res;
    try {
      res = await tool.execute(realArgs, ctx);
    } catch (err) {
      return { ok: false, why: `step ${i} (${s.tool}) threw: ${String(err).slice(0, 200)}` };
    }
    const content = swapPath(res.content ?? '', dir, project);
    const wantFail = s.expect === 'fail';
    if (s.tool === 'run_command') {
      const code = exitCode(content);
      if (wantFail ? code === 0 : code !== 0) return { ok: false, why: `step ${i} run_command exit ${code} (expected ${wantFail ? 'failure' : '0'}): ${content.slice(0, 400)}` };
    } else if (Boolean(res.isError) !== wantFail) {
      return { ok: false, why: `step ${i} ${s.tool} ${res.isError ? 'errored' : 'succeeded'} (expected ${wantFail ? 'error' : 'success'}): ${content.slice(0, 300)}` };
    }
    messages.push({ role: 'assistant', content: assistantTurn(s.think, s.say, nativeToolCall({ name: s.tool, arguments: s.args ?? {} })) });
    messages.push({ role: 'user', content: nativeToolResponse(capOutput(s.tool, content)) });
  }
  messages.push({ role: 'assistant', content: assistantTurn(t.final_think, t.final, null) });

  if (t.check?.command) {
    for (const [rel, content] of Object.entries(t.check_files ?? {})) {
      const abs = path.join(dir, rel);
      fs.mkdirSync(path.dirname(abs), { recursive: true });
      fs.writeFileSync(abs, content);
    }
    const res = await getTool('run_command')!.execute({ command: t.check.command, shell: t.check.shell ?? 'powershell', timeout_ms: 300_000 }, ctx);
    if (exitCode(res.content) !== 0) return { ok: false, why: `check failed: ${res.content.slice(0, 400)}` };
  }

  const scrubbed = { messages: messages.map((m) => ({ ...m, content: redactSecrets(m.content).text })) };
  const v = validateChatExample(scrubbed);
  if (typeof v === 'string') return { ok: false, why: `invalid example: ${v}` };
  fs.rmSync(dir, { recursive: true, force: true });
  return { ok: true, example: v };
}

// ───────── main ─────────

const argv = process.argv.slice(2);
const [input, output] = argv.filter((a) => !a.startsWith('--') && !/^\d+$/.test(a));
const concurrency = Number(argv[argv.indexOf('--concurrency') + 1]) || 3;
if (!input || !output) {
  console.error('usage: replay-traces.ts <traces.jsonl> <out.jsonl> [--concurrency N]');
  process.exit(2);
}
const settings: GlobalSettings = { ...defaultSettings(), shell: 'powershell' };
const root = fs.mkdtempSync(path.join(os.tmpdir(), 'somnus-replay-'));
const traces = readJsonl(input) as Trace[];
const results = await mapLimit(traces, concurrency, async (t) => ({ id: t?.id ?? '?', r: await replay(t, root, settings).catch((e) => ({ ok: false as const, why: String(e) })) }));
const examples = results.flatMap(({ r }) => (r.ok ? [r.example] : []));
const failures = results.flatMap(({ id, r }) => (r.ok ? [] : [{ id, why: r.why }]));
fs.writeFileSync(output, examples.map((e) => JSON.stringify(e)).join('\n') + (examples.length ? '\n' : ''));
fs.writeFileSync(`${output}.failures.json`, JSON.stringify(failures, null, 2));
console.log(JSON.stringify({ input: path.basename(input), traces: traces.length, examples: examples.length, failed: failures.length, topFailures: failures.slice(0, 8) }));
