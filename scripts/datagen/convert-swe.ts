/**
 * Converts resolved SWE-smith trajectories (Claude 3.7 Sonnet fixing real repository bugs with bash and
 * str_replace_editor, dumped by dump-swe-smith.py) into Somnus training examples: the tools are mapped onto Claude
 * Code's names and run through the Claude-chat importer (episodeToExamples), so tool mapping, result trimming and
 * windowing are identical to the imported Claude chats. Only the first and the last window of each trajectory are
 * kept (exploring/reproducing, and fixing/verifying/summarizing) — middle "[Progress so far]" windows taught v2 to loop.
 *
 *   npx tsx scripts/datagen/convert-swe.ts <swe-smith-resolved.jsonl> <out.jsonl> [--windows first,last]
 */
import fs from 'node:fs';
import readline from 'node:readline';
import type { ChatExample } from '../../src/shared/protocol';
import { CLAUDE_IMPORT_DEFAULTS, episodeToExamples, type Episode, type ToolStep } from '../../src/server/training/claudeImport';

interface SweMessage {
  role: string;
  content?: string | { type: string; text?: string }[];
  tool_calls?: { id: string; function: { name: string; arguments: string | Record<string, unknown> } }[];
  tool_call_ids?: string[];
}

const text = (c: SweMessage['content']) => (typeof c === 'string' ? c : (c ?? []).map((p) => p.text ?? '').join(''));

function cleanObservation(s: string): string {
  return s
    .replace(/\r\n/g, '\n')
    .replace(/^OBSERVATION:\n?/, '')
    .replace(/^Here's the result of running `cat -n` on [^\n]*:\n/, '')
    .replace(/^\n+|\s+$/g, ''); // keep the leading spaces of numbered lines
}

/** SWE-agent tools → Claude Code tool calls (null = a tool Somnus has no equivalent for: the episode stops there). */
function toClaudeCall(name: string, a: Record<string, unknown>, result: string): { name: string; arguments: Record<string, unknown> } | null {
  if (name === 'bash') return typeof a.command === 'string' ? { name: 'Bash', arguments: { command: a.command } } : null;
  if (name !== 'str_replace_editor') return null;
  const path = typeof a.path === 'string' ? a.path : '';
  switch (a.command) {
    case 'view': {
      if (/files and directories up to 2 levels deep/.test(result)) return { name: 'Bash', arguments: { command: `find ${path} -maxdepth 2 -not -path '*/.*'` } };
      const range = Array.isArray(a.view_range) ? (a.view_range as number[]) : null;
      const args: Record<string, unknown> = { file_path: path };
      if (range && range[0] > 0) {
        args.offset = range[0];
        if (range[1] > 0) args.limit = range[1] - range[0] + 1;
      }
      return { name: 'Read', arguments: args };
    }
    case 'create':
      return typeof a.file_text === 'string' ? { name: 'Write', arguments: { file_path: path, content: a.file_text } } : null;
    case 'str_replace':
      return typeof a.old_str === 'string' ? { name: 'Edit', arguments: { file_path: path, old_string: a.old_str, new_string: typeof a.new_str === 'string' ? a.new_str : '' } } : null;
    default:
      return null; // insert / undo_edit
  }
}

/** complete = Claude finished with a summary (submit); otherwise the run hit the harness's time/cost limit. */
function toEpisode(id: string, messages: SweMessage[]): { episode: Episode; complete: boolean } | null {
  const repo = (/^[^_]+__([^.]+)/.exec(id)?.[1] ?? 'repo').replace(/[^\w.-]/g, '_');
  const project = `C:/Users/you/Projects/${repo}`;
  const swap = (s: string) => s.replace(/\/testbed/g, project);
  const first = text(messages.find((m) => m.role === 'user')?.content);
  const pr = /<pr_description>\s*([\s\S]*?)\s*<\/pr_description>/.exec(first)?.[1];
  const failing = /<failing_test>\s*([\s\S]*?)\s*<\/failing_test>/.exec(first)?.[1];
  const prompt = pr
    ? `${pr}\n\nFix this in the project (don't change the tests).`
    : failing
      ? `The test \`${failing.trim()}\` is failing. Find the cause and fix it (don't change the test).`
      : null;
  if (!prompt) return null;
  const results = new Map<string, string>();
  for (const m of messages) if (m.role === 'tool') for (const tid of m.tool_call_ids ?? []) results.set(tid, swap(cleanObservation(text(m.content))));

  const steps: ToolStep[] = [];
  let summary: string | null = null;
  for (const [i, m] of messages.entries()) {
    if (m.role !== 'assistant') continue;
    const calls = m.tool_calls ?? [];
    if (!calls.length && /^Exit due to/.test(text(m.content).trim())) break;
    const said = swap(text(m.content)).trim();
    if (calls.some((c) => c.function.name === 'submit')) {
      summary = said;
      break;
    }
    const step: ToolStep = { msgId: `${id}-${i}`, thinking: '', text: said, calls: [], results: new Map() };
    for (const c of calls) {
      const raw = typeof c.function.arguments === 'string' ? JSON.parse(c.function.arguments) : c.function.arguments;
      const args = JSON.parse(swap(JSON.stringify(raw ?? {})));
      const result = results.get(c.id) ?? '';
      const mapped = toClaudeCall(c.function.name, args, result);
      // unsupported tool: keep the name so the importer cuts the episode here
      step.calls.push(mapped ? { id: c.id, ...mapped } : { id: c.id, name: `swe_${c.function.name}`, arguments: args });
      step.results.set(c.id, { content: result || '(no output)', error: /^(ERROR|Error|Traceback)/.test(result) });
    }
    steps.push(step);
  }
  const complete = Boolean(summary && summary.length >= 40);
  if (complete) steps.push({ msgId: `${id}-final`, thinking: '', text: summary!, calls: [], results: new Map() });
  return { episode: { prompt, steps, interrupted: false, cwd: project.replace(/\//g, '\\') }, complete };
}

// ───────── main ─────────

const argv = process.argv.slice(2);
const [input, output] = argv.filter((a) => !a.startsWith('--'));
const keep = (argv.includes('--windows') ? argv[argv.indexOf('--windows') + 1] : 'first,last').split(',');
if (!input || !output) {
  console.error('usage: convert-swe.ts <in.jsonl> <out.jsonl> [--windows first,last]');
  process.exit(2);
}
const opts = { ...CLAUDE_IMPORT_DEFAULTS, projects: [], includeThinking: false, sinceDays: null, maxExamples: 1e9, windowChars: 11000, maxResultChars: 1500 };
const out = fs.createWriteStream(output);
const stats = { trajectories: 0, episodes: 0, examples: 0, finished: 0, cutOff: 0, singleWindow: 0, skipped: 0, cutAt: {} as Record<string, number> };
const rl = readline.createInterface({ input: fs.createReadStream(input, 'utf8'), crlfDelay: Infinity });
for await (const line of rl) {
  if (!line.trim()) continue;
  stats.trajectories++;
  const r = JSON.parse(line) as { instance_id: string; messages: SweMessage[] };
  const conv = toEpisode(r.instance_id, r.messages);
  if (!conv) {
    stats.skipped++;
    continue;
  }
  const res = episodeToExamples(conv.episode, opts);
  if (res.cutAtTool) stats.cutAt[res.cutAtTool] = (stats.cutAt[res.cutAtTool] ?? 0) + 1;
  const ex = res.examples;
  if (!ex.length) {
    stats.skipped++;
    continue;
  }
  stats.episodes++;
  // a run cut off by the harness has no ending worth learning: keep only its first window
  const wantLast = conv.complete && keep.includes('last');
  const picked: ChatExample[] = ex.length === 1 ? ex : [...(keep.includes('first') ? [ex[0]] : []), ...(wantLast ? [ex[ex.length - 1]] : [])];
  if (ex.length === 1) stats.singleWindow++;
  if (conv.complete) stats.finished++;
  else stats.cutOff++;
  for (const e of picked) out.write(JSON.stringify(e) + '\n');
  stats.examples += picked.length;
}
await new Promise((r) => out.end(r));
console.log(JSON.stringify(stats));
