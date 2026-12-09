/**
 * Claude Code chats → training JSONL, without the UI (SPEC-PHASE3.md §23.4).
 *
 *   npx tsx scripts/import-claude-chats.ts [--out file.jsonl] [--projects a,b] [--max 2000] [--since-days 90]
 *                                          [--no-thinking] [--sidechains] [--window 7000] [--list]
 *
 * `--list` only prints the projects with transcripts. The JSONL can be uploaded to a Train dataset
 * ("Upload JSONL") or, simpler, use the "Claude Code chats" source in the Train tab which does the same in-app.
 */
import fs from 'node:fs';
import path from 'node:path';
import { CLAUDE_IMPORT_DEFAULTS, importClaudeChats, scanClaudeProjects } from '../src/server/training/claudeImport';

function arg(name: string): string | null {
  const i = process.argv.indexOf(`--${name}`);
  return i >= 0 && i + 1 < process.argv.length ? process.argv[i + 1] : null;
}
const flag = (name: string) => process.argv.includes(`--${name}`);

async function main() {
  if (flag('list')) {
    const projects = await scanClaudeProjects();
    for (const p of projects) {
      console.log(`${(p.bytes / 1024 / 1024).toFixed(0).padStart(6)} MB  ${String(p.sessions).padStart(3)} sessions  ${p.id}  →  ${p.cwd ?? '?'}`);
    }
    return;
  }
  const out = arg('out') ?? path.join(process.cwd(), 'claude-chats.jsonl');
  const projects = (arg('projects') ?? '').split(',').map((s) => s.trim()).filter(Boolean);
  const max = Number(arg('max') ?? CLAUDE_IMPORT_DEFAULTS.maxExamples);
  const since = arg('since-days');
  const window = Number(arg('window') ?? CLAUDE_IMPORT_DEFAULTS.windowChars);
  const stream = fs.createWriteStream(out, { encoding: 'utf8' });
  let lastLine = '';
  const stats = await importClaudeChats(
    {
      projects,
      includeThinking: !flag('no-thinking'),
      sinceDays: since ? Number(since) : null,
      maxExamples: max,
      includeSidechains: flag('sidechains'),
      windowChars: window,
    },
    async (examples) => {
      stream.write(examples.map((e) => JSON.stringify(e)).join('\n') + '\n');
    },
    {
      progress: (f, detail) => {
        const line = `${Math.round(f * 100)}% ${detail}`;
        if (line !== lastLine) process.stderr.write(`\r${line.padEnd(100)}`);
        lastLine = line;
      },
    },
  );
  await new Promise<void>((resolve) => stream.end(resolve));
  process.stderr.write('\n');
  console.log(JSON.stringify({ out, ...stats }, null, 2));
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
