import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import type { Effort, GlobalSettings, ModelInfo, Session } from '../../shared/protocol';
import { knowledgeBlock, knowledgeStore, MAX_PROMPT_CARDS } from '../knowledge/index';
import { loadDetectedApps } from '../skills/detect';
import { loadSkills, matchSkills, skillsBlock, taskTextOf } from '../skills/index';
import type { ToolDefinition } from '../tools/types';

/** System prompts for chat and code mode (SPEC.md §9, SPEC-PHASE2 §P6, SPEC-PHASE3 §1.3 / §4.2 / §8). */

/** User-visible product name (SPEC-PHASE3 §8). Internal identifiers (data dir, .localclaude/) keep the old name. */
export const PRODUCT_NAME = 'Somnus AI DevTool';
/** The agent's name in both modes. */
export const AGENT_NAME = 'Somnus';

const MAX_INSTRUCTION_FILE_BYTES = 20 * 1024;
const MAX_TOP_LEVEL_ENTRIES = 40;
/** Project instruction files read from the workspace root, in this order. */
export const PROJECT_INSTRUCTION_FILES = ['SOMNUS.md', 'LOCALCLAUDE.md', 'AGENTS.md', 'CLAUDE.md'] as const;
/** Global instruction files read from the data dir (apply to every project). */
export const GLOBAL_INSTRUCTION_FILES = ['SOMNUS.md', 'LOCALCLAUDE.md'] as const;
const GIT_BASH_PATHS = ['C:\\Program Files\\Git\\bin\\bash.exe', 'C:\\Program Files (x86)\\Git\\bin\\bash.exe'];

export interface ChatPromptOptions {
  modelName: string;
  model: ModelInfo | null;
  settings: GlobalSettings;
  effort: Effort;
  summary: string | null;
  now?: Date;
}

export interface CodePromptOptions {
  model: ModelInfo | null;
  session: Session;
  settings: GlobalSettings;
  tools: ToolDefinition[];
  protocol: 'native' | 'text';
  summary: string | null;
  /** Config data dir: global SOMNUS.md / LOCALCLAUDE.md and learnings/GLOBAL.md; null to skip */
  dataDir: string | null;
  now?: Date;
  platform?: NodeJS.Platform;
}

export function formatLocalDate(d: Date): string {
  const y = d.getFullYear();
  const m = String(d.getMonth() + 1).padStart(2, '0');
  const day = String(d.getDate()).padStart(2, '0');
  const weekday = d.toLocaleDateString('en-US', { weekday: 'long' });
  return `${y}-${m}-${day} (${weekday})`;
}

export function osName(platform: NodeJS.Platform = process.platform): string {
  if (platform === 'win32') {
    const build = Number(os.release().split('.')[2] ?? 0);
    return build >= 22000 ? 'Windows 11' : 'Windows';
  }
  if (platform === 'darwin') return 'macOS';
  if (platform === 'linux') return 'Linux';
  return platform;
}

function effortHint(effort: Effort): string | null {
  if (effort === 'off' || effort === 'low') return 'Be quick and direct.';
  if (effort === 'high') return 'Think carefully and check your work thoroughly.';
  return null;
}

function summaryBlock(summary: string | null, mode: 'chat' | 'code' = 'chat'): string | null {
  if (!summary || !summary.trim()) return null;
  const how =
    mode === 'code'
      ? "This summary replaces it — rely on it. Files listed under \"Files already read\" are known: do not read them again in full; when you need a specific part, use read_file with offset and limit. Re-read other files only when you need exact details:"
      : 'This summary replaces it — rely on it:';
  return `# Summary of the earlier conversation\nThe earlier part of this conversation was compacted to save context. ${how}\n\n${summary.trim()}`;
}

// ───────────────────────────── chat ─────────────────────────────

export function buildChatSystemPrompt(opts: ChatPromptOptions): string {
  const now = opts.now ?? new Date();
  const lines = [
    `You are ${AGENT_NAME}, a helpful assistant in ${PRODUCT_NAME}, running locally on the user's computer via Ollama (model: ${opts.modelName || 'unknown'}).`,
    `Today's date is ${formatLocalDate(now)}.`,
    '',
    '- Answer clearly and helpfully. Match the length of your answer to the question: short questions get short answers.',
    '- Use Markdown when it improves readability: headings for long answers, lists, tables, and fenced code blocks with a language tag.',
    "- Be honest. If you are not sure or don't know something, say so instead of guessing. Your knowledge has a cutoff date and you cannot browse the web in this chat.",
  ];
  const hint = effortHint(opts.effort);
  if (hint) lines.push(`- ${hint}`);
  if (opts.model && !opts.model.capabilities.vision && opts.settings.autoVisionRouting) {
    lines.push(
      '- You cannot see images yourself. Images the user attaches are given to you as a detailed description written by a vision model; treat that description as what the image shows.',
    );
  }
  const parts = [lines.join('\n')];
  if (opts.settings.chatSystemPrompt?.trim()) {
    parts.push(`# User instructions\n${opts.settings.chatSystemPrompt.trim()}`);
  }
  const s = summaryBlock(opts.summary);
  if (s) parts.push(s);
  return parts.join('\n\n');
}

// ───────────────────────────── code ─────────────────────────────

function readInstructionFile(file: string): string | null {
  try {
    const stat = fs.statSync(file);
    if (!stat.isFile()) return null;
    const fd = fs.openSync(file, 'r');
    try {
      const len = Math.min(stat.size, MAX_INSTRUCTION_FILE_BYTES);
      const buf = Buffer.alloc(len);
      fs.readSync(fd, buf, 0, len, 0);
      let text = buf.toString('utf8');
      if (text.charCodeAt(0) === 0xfeff) text = text.slice(1);
      if (stat.size > MAX_INSTRUCTION_FILE_BYTES) {
        text = text.replace(/\uFFFD+$/, '') + '\n\n[… truncated: file is larger than 20 KB]';
      }
      return text.trim() ? text.trim() : null;
    } finally {
      fs.closeSync(fd);
    }
  } catch {
    return null;
  }
}

function topLevelEntries(workspace: string): string {
  try {
    const entries = fs.readdirSync(workspace, { withFileTypes: true });
    entries.sort((a, b) => {
      const ad = a.isDirectory() ? 0 : 1;
      const bd = b.isDirectory() ? 0 : 1;
      return ad - bd || a.name.localeCompare(b.name);
    });
    if (entries.length === 0) return '(empty folder)';
    const shown = entries.slice(0, MAX_TOP_LEVEL_ENTRIES).map((e) => (e.isDirectory() ? `${e.name}/` : e.name));
    let text = shown.join(', ');
    if (entries.length > MAX_TOP_LEVEL_ENTRIES) text += `, … (${entries.length - MAX_TOP_LEVEL_ENTRIES} more)`;
    return text;
  } catch (e) {
    return `(could not list the folder: ${(e as Error).message})`;
  }
}

function shellSection(shell: GlobalSettings['shell'], platform: NodeJS.Platform): { name: string; notes: string[] } {
  if (platform !== 'win32') {
    return {
      name: 'bash',
      notes: [
        'Standard bash syntax: chain with `&&`, set variables with `export NAME=value`.',
        'Commands cannot read input: pass non-interactive flags such as `-y` / `--yes`.',
      ],
    };
  }
  const gitBash = shell === 'bash' && GIT_BASH_PATHS.some((p) => fs.existsSync(p));
  if (gitBash) {
    return {
      name: 'Git Bash (bash on Windows)',
      notes: [
        'bash syntax: chain with `&&`, `export NAME=value`. Windows drives are `/c/Users/...`; Windows programs (node, npm, python, git) work normally.',
        'Commands cannot read input: pass non-interactive flags such as `-y` / `--yes`.',
      ],
    };
  }
  if (shell === 'cmd') {
    return {
      name: 'cmd.exe',
      notes: [
        'cmd syntax: chain with `&&`; set variables with `set NAME=value`; list files with `dir`, print files with `type`, search with `findstr`.',
        'Unix tools such as `ls`, `cat`, `grep`, `rm -rf` do not exist — use the read_file / list_directory / grep / glob tools instead.',
        'Commands cannot read input: pass non-interactive flags such as `-y` / `--yes`.',
      ],
    };
  }
  return {
    name: 'Windows PowerShell 5.1',
    notes: [
      'Chain commands with `;`. `&&` and `||` are NOT supported in PowerShell 5.1 and cause a parser error. To run B only if A succeeded: `A; if ($?) { B }`.',
      'Environment variables: `$env:NAME = "value"` (not `export` or `set`). Read one with `$env:NAME`.',
      'Useful cmdlets: `Get-ChildItem` (list), `Get-Content` (read), `Select-String` (search), `Test-Path`, `New-Item -ItemType Directory -Force <dir>`, `Remove-Item -Recurse -Force <path>`.',
      'Unix tools such as `grep`, `sed`, `awk`, `head`, `tail`, `touch`, `rm -rf`, `export` do not exist. For searching and reading files prefer the grep / glob / read_file tools.',
      'Quote paths that contain spaces. To run a program whose path is quoted, use the call operator: `& "C:\\Program Files\\x\\tool.exe" arg`.',
      'Use `npm` / `npx` normally; only if they fail with an execution-policy error, use `npm.cmd` / `npx.cmd`.',
      'Commands cannot read input: pass non-interactive flags such as `-y` / `--yes`.',
    ],
  };
}

function modeBlock(mode: Session['settings']['permissionMode']): string {
  switch (mode) {
    case 'plan':
      return [
        '# Plan mode (active)',
        'You are in PLAN MODE: you may only read and investigate. File edits and commands are blocked — do not try them.',
        'Explore the relevant code thoroughly, then end your turn with a concise numbered implementation plan: the files to change, what to change in each, and how the result will be verified (build/test commands). The user will switch modes to let you execute it.',
      ].join('\n');
    case 'acceptEdits':
      return [
        '# Permissions',
        'File edits inside the workspace are applied automatically. Commands and requests to external websites may need the user\'s approval. If the user denies an action, do not retry it — follow their feedback or choose another approach.',
      ].join('\n');
    case 'bypass':
      return [
        '# Permissions',
        'All tool calls are approved automatically, so nobody reviews your commands before they run. Double-check anything destructive before running it.',
      ].join('\n');
    default:
      return [
        '# Permissions',
        'File edits, commands and requests to external websites may need the user\'s approval. Just make the call; the user is asked automatically. If the user denies an action, do not retry it — follow their feedback or choose another approach.',
      ].join('\n');
  }
}

function textProtocolBlock(tools: ToolDefinition[]): string {
  const example = tools.find((t) => t.name === 'read_file')
    ? { name: 'read_file', arguments: { path: 'src/index.ts' } }
    : { name: tools[0]?.name ?? 'tool_name', arguments: {} };
  const toolDocs = tools
    .map((t) => `## ${t.name}\n${t.description.trim()}\nParameters (JSON Schema): ${JSON.stringify(t.parameters)}`)
    .join('\n\n');
  return [
    '# Tools',
    'You have the tools listed below. To call a tool, write a tool call block in exactly this format:',
    '',
    '<tool_call>',
    JSON.stringify(example),
    '</tool_call>',
    '',
    'Rules for tool calls:',
    '- The text between the tags must be one valid JSON object with "name" and "arguments". Inside JSON strings, escape newlines as \\n, quotes as \\" and backslashes as \\\\.',
    '- You may put several tool call blocks in one message; they run in order.',
    '- After a tool call, stop and wait for the <tool_result>. Never write a <tool_result> yourself and never invent tool output.',
    '- When the task is complete, reply normally without any tool call.',
    '',
    toolDocs,
  ].join('\n');
}

function projectInstructions(workspace: string, dataDir: string | null): string | null {
  const sections: string[] = [];
  const seen = new Set<string>();
  // Identical content is included once (same file seen twice on case-insensitive file systems, or copied files).
  const firstTime = (text: string) => {
    const key = text.slice(0, 200);
    if (seen.has(key)) return false;
    seen.add(key);
    return true;
  };
  for (const name of PROJECT_INSTRUCTION_FILES) {
    const text = readInstructionFile(path.join(workspace, name));
    if (text && firstTime(text)) sections.push(`## ${name}\n${text}`);
  }
  if (dataDir) {
    for (const name of GLOBAL_INSTRUCTION_FILES) {
      const file = path.join(dataDir, name);
      const text = readInstructionFile(file);
      if (text && firstTime(text)) sections.push(`## Global instructions (${file})\n${text}`);
    }
  }
  if (sections.length === 0) return null;
  return `# Project instructions\nThese instructions come from the project and the user. Follow them; they take precedence over the general workflow above when they conflict.\n\n${sections.join('\n\n')}`;
}

function freePortHint(shell: GlobalSettings['shell'], platform: NodeJS.Platform): string {
  if (platform !== 'win32') return ' (`lsof -ti tcp:3000` prints it; then `kill <pid>`)';
  if (shell === 'bash' && GIT_BASH_PATHS.some((p) => fs.existsSync(p))) {
    return ' (`netstat -ano | grep LISTENING | grep :3000` shows it; then `taskkill //PID <pid> //F`)';
  }
  if (shell === 'cmd') return ' (`netstat -ano | findstr LISTENING | findstr :3000` shows it; then `taskkill /PID <pid> /F`)';
  return ' (`Get-NetTCPConnection -LocalPort 3000 -State Listen | Select-Object -ExpandProperty OwningProcess` prints it; then `Stop-Process -Id <pid>`)';
}

/** "# Seeing your work" (SPEC-PHASE2 §P6) — only mentions the tool groups that are enabled for this session. */
function seeingBlock(has: (name: string) => boolean, model: ModelInfo | null, settings: GlobalSettings): string | null {
  const browser = has('browser');
  const terminal = has('terminal');
  const viewImage = has('view_image');
  const screenshot = has('take_screenshot');
  const trustLine =
    'Images from the user may arrive as a description written by a vision model — trust it as what the image shows.';
  if (!browser && !terminal && !viewImage && !screenshot) {
    return model && !model.capabilities.vision && settings.autoVisionRouting ? `# Seeing your work\n- ${trustLine}` : null;
  }
  const lines = ['# Seeing your work'];
  if (browser || viewImage || screenshot) {
    lines.push(
      `- You can SEE: screenshots and images are shown to you (directly, or as a detailed description from a vision model if you can't see images yourself). ${trustLine}`,
    );
  } else {
    lines.push(`- ${trustLine}`);
  }
  if (browser) {
    const start = has('start_process') ? 'start the dev server with start_process (wait_for its ready line) → ' : '';
    const look = screenshot ? 'take_screenshot (target "browser")' : 'browser action "screenshot"';
    lines.push(
      `- Web apps: ${start}browser action "open" with the URL → browser action "console" to check for errors → ${look} to check the visual result → click/type with the browser to test the flows → fix → reload and check again. Never declare a UI task done without looking at it. Local HTML files open with a file:/// URL.`,
    );
  } else if (screenshot) {
    lines.push('- Never declare a visual task done without looking at the result.');
  }
  if (terminal) {
    lines.push(
      '- Interactive programs (prompts, REPLs, CLIs that ask questions, TUIs) → terminal: action "open", then answer the prompts with action "send". Use run_command for normal one-shot commands.',
    );
  }
  if (viewImage) lines.push('- Image files in the project (screenshots, mockups, charts) → view_image.');
  if (screenshot) lines.push('- Desktop apps and games → take_screenshot (target "screen"); the user is asked first.');
  return lines.join('\n');
}

/** "# MCP tools" (SPEC-PHASE3 §16) — which `.mcp.json` servers are available and what they offer. */
export function mcpBlock(tools: ToolDefinition[]): string | null {
  const servers = new Map<string, { names: string[]; serverName: string | null; instructions: string | null; readOnly: string[] }>();
  for (const t of tools) {
    const src = t.source;
    if (!src || src.kind !== 'mcp') continue;
    let entry = servers.get(src.server);
    if (!entry) {
      entry = { names: [], serverName: src.serverName ?? null, instructions: src.instructions ?? null, readOnly: [] };
      servers.set(src.server, entry);
    }
    entry.names.push(t.name);
    if (t.allowedInPlanMode) entry.readOnly.push(t.name);
  }
  if (!servers.size) return null;
  const lines = [
    '# MCP tools',
    'The project declares MCP servers in `.mcp.json`. Their tools are yours under the name `<server>__<tool>`; they talk to the project\'s own services directly, so prefer them over rebuilding the same calls with http_request or scripts. Before you change anything, call the read-only tools to learn what the service provides and what its data looks like; read each tool\'s description for its parameters.',
  ];
  for (const [server, info] of servers) {
    const title = info.serverName && info.serverName !== server ? `\`${server}\` (${info.serverName})` : `\`${server}\``;
    lines.push(`- ${title}: ${info.names.join(', ')}${info.readOnly.length ? ` — read-only: ${info.readOnly.join(', ')}` : ''}`);
    if (info.instructions) lines.push(`  ${info.instructions.replace(/\s+/g, ' ').trim().slice(0, 600)}`);
  }
  return lines.join('\n');
}

// ───────────────────────────── skills (SPEC-PHASE3 §23.1) ─────────────────────────────

/** `# Skills` for the code prompt: never throws (a broken skills folder must not stop a session). */
export function skillsSection(workspace: string, dataDir: string | null, session: Pick<Session, 'messages'>): string | null {
  try {
    const apps = loadDetectedApps(dataDir);
    const skills = loadSkills({ dataDir, workspace, apps });
    if (skills.length === 0) return null;
    const matched = matchSkills(skills, taskTextOf(session.messages));
    return skillsBlock(skills, matched);
  } catch {
    return null;
  }
}

/** `# What you know …` for the code prompt: the top cards for the task text. Never throws. */
export function knowledgeSection(workspace: string, dataDir: string | null, session: Pick<Session, 'messages'>): string | null {
  try {
    const store = knowledgeStore(dataDir);
    if (!store) return null;
    const text = taskTextOf(session.messages);
    if (!text.trim()) return null;
    return knowledgeBlock(store.search(text, { workspace, limit: MAX_PROMPT_CARDS }));
  } catch {
    return null;
  }
}

// ───────────────────────────── learnings (SPEC-PHASE3 §4.2) ─────────────────────────────

/** The whole "# Lessons learned" section is kept at most this many UTF-8 bytes. */
export const MAX_LEARNINGS_BYTES = 6 * 1024;
const MAX_LEARNINGS_FILE_READ_BYTES = 256 * 1024;
const LEARNINGS_HEADER =
  '# Lessons learned (from previous runs)\nLessons recorded by earlier autonomous runs. Apply them when they are relevant; the request and the project instructions take precedence.';
const OLDER_LESSONS_NOTE = '(older lessons omitted)';

export function projectLearningsFile(workspace: string): string {
  return path.join(workspace, '.localclaude', 'LEARNINGS.md');
}

export function globalLearningsFile(dataDir: string): string {
  return path.join(dataDir, 'learnings', 'GLOBAL.md');
}

function readLearnings(file: string): string | null {
  try {
    const stat = fs.statSync(file);
    if (!stat.isFile() || stat.size === 0) return null;
    const fd = fs.openSync(file, 'r');
    let text: string;
    try {
      // Newest lessons are at the end: read the tail of very large files.
      const len = Math.min(stat.size, MAX_LEARNINGS_FILE_READ_BYTES);
      const buf = Buffer.alloc(len);
      fs.readSync(fd, buf, 0, len, stat.size - len);
      text = buf.toString('utf8');
    } finally {
      fs.closeSync(fd);
    }
    if (text.charCodeAt(0) === 0xfeff) text = text.slice(1);
    const cleaned = text
      .replace(/\r\n?/g, '\n')
      .replace(/<!--[\s\S]*?-->/g, '')
      .split('\n')
      .filter((line) => !/^\s{0,3}#{1,6}\s/.test(line) && !/^�/.test(line))
      .join('\n')
      .replace(/\n{3,}/g, '\n\n')
      .trim();
    return cleaned || null;
  } catch {
    return null;
  }
}

const byteLength = (s: string) => Buffer.byteLength(s, 'utf8');

/** Keeps the last lines of `text` (the newest lessons) that fit into maxBytes. */
function fitTail(text: string, maxBytes: number): string {
  if (byteLength(text) <= maxBytes) return text;
  const noteBytes = byteLength(OLDER_LESSONS_NOTE) + 1;
  const lines = text.split('\n');
  const kept: string[] = [];
  let used = noteBytes;
  for (let i = lines.length - 1; i >= 0; i--) {
    const size = byteLength(lines[i]) + 1;
    if (used + size > maxBytes) break;
    kept.unshift(lines[i]);
    used += size;
  }
  if (kept.length === 0) {
    const room = Math.max(0, maxBytes - noteBytes);
    let last = lines[lines.length - 1] ?? '';
    while (last && byteLength(last) > room) last = last.slice(0, Math.max(0, Math.floor(last.length * 0.9) - 1));
    return last ? `${OLDER_LESSONS_NOTE}\n${last}` : OLDER_LESSONS_NOTE;
  }
  return `${OLDER_LESSONS_NOTE}\n${kept.join('\n').trim()}`;
}

/** "# Lessons learned" from <workspace>/.localclaude/LEARNINGS.md and <dataDir>/learnings/GLOBAL.md (≤ 6 KB). */
export function learningsBlock(workspace: string, dataDir: string | null, maxBytes = MAX_LEARNINGS_BYTES): string | null {
  const parts: { heading: string; text: string }[] = [];
  const project = readLearnings(projectLearningsFile(workspace));
  if (project) parts.push({ heading: '## This project', text: project });
  const global = dataDir ? readLearnings(globalLearningsFile(dataDir)) : null;
  if (global) parts.push({ heading: '## General', text: global });
  if (parts.length === 0) return null;

  const overhead = byteLength(LEARNINGS_HEADER) + parts.reduce((sum, p) => sum + byteLength(p.heading) + 4, 0);
  let budget = Math.max(0, maxBytes - overhead);
  // Fair split: a part that needs less than its share gives the rest to the other part.
  const sizes = parts.map((p) => byteLength(p.text));
  const shares = new Array<number>(parts.length).fill(0);
  let open = parts.map((_, i) => i);
  while (open.length > 0) {
    const share = Math.floor(budget / open.length);
    const small = open.filter((i) => sizes[i] <= share);
    if (small.length === 0) {
      for (const i of open) shares[i] = share;
      break;
    }
    for (const i of small) {
      shares[i] = sizes[i];
      budget -= sizes[i];
    }
    open = open.filter((i) => !small.includes(i));
  }
  const sections = parts.map((p, i) => `${p.heading}\n${fitTail(p.text, shares[i])}`);
  return `${LEARNINGS_HEADER}\n\n${sections.join('\n\n')}`;
}

export function buildCodeSystemPrompt(opts: CodePromptOptions): string {
  const { session, settings } = opts;
  const platform = opts.platform ?? process.platform;
  const now = opts.now ?? new Date();
  const workspace = session.workspace ?? process.cwd();
  const modelName = session.settings.model || opts.model?.name || 'unknown';
  const shell = shellSection(settings.shell, platform);
  const isGit = fs.existsSync(path.join(workspace, '.git'));
  const toolNames = new Set(opts.tools.map((t) => t.name));
  const has = (name: string) => toolNames.has(name);

  const parts: string[] = [];

  parts.push(
    `You are ${AGENT_NAME}, the autonomous developer agent of ${PRODUCT_NAME}, running locally via Ollama (model: ${modelName}). You complete tasks end-to-end inside the user's project by using tools: you explore the code, make changes, run commands, check the results and fix problems until the task is done.`,
  );

  parts.push(
    [
      '# Environment',
      `- Workspace (project root): ${workspace} — relative paths in tool calls resolve against it.`,
      `- Operating system: ${osName(platform)}`,
      `- Shell used by run_command and start_process: ${shell.name}`,
      `- Today's date: ${formatLocalDate(now)}`,
      `- Git repository: ${isGit ? 'yes' : 'no'}`,
      `- Top-level entries: ${topLevelEntries(workspace)}`,
      '',
      `## Shell syntax (${shell.name})`,
      ...shell.notes.map((n) => `- ${n}`),
    ].join('\n'),
  );

  const workflow: string[] = [
    '# How to work',
    '1. **Understand before changing.** Explore the relevant code first (list_directory, glob, grep, read_file). Never guess what a file contains — read it. Look at package.json / pyproject.toml / README to learn how the project is built, run and tested. Do not re-read a file whose contents are already summarized in the conversation summary unless you need a specific part — use read_file with offset/limit for that.',
    '2. **Plan multi-step work.** For any task with more than two steps, create a todo list with todo_write right away. Keep exactly one item in_progress, and update the list as you finish each step.',
    '3. **Make focused changes.** Prefer edit_file for changing existing files: read the file first, and copy old_string exactly from the file (same indentation and whitespace), including enough surrounding lines to make it unique. Use write_file for new files or complete rewrites. Follow the existing code style.',
    '4. **Verify every change.** After editing, run the build, typecheck, tests or the program itself with run_command and read the output. A task is not done until you have seen it work.',
    '5. **Fix the root cause.** When something fails, read the whole error message, open the file and line it points to, understand why it fails, fix it, and run the command again. Repeat until it passes. Do not hide errors (deleting tests, catching and ignoring exceptions) unless the user asked for it.',
    '6. **Servers and watchers never exit** — never start them with run_command. Use start_process (set wait_for to text the server prints when ready, e.g. "Local:" or "listening on"), then check it with http_request or read_process_output, and stop it with stop_process when you are finished.',
    '7. **Learn from failed calls.** If a tool call returns an error, read it and change something before trying again. Never repeat the exact same failing call.',
    `8. **Be safe.** Stay inside the workspace. Do not run destructive commands (deleting data or files you did not create, \`git reset --hard\`, \`git push --force\`, dropping databases) unless the user explicitly asked for it. **Never kill processes by name** (e.g. all node.exe) — that would kill ${PRODUCT_NAME} itself (it runs as node.exe) and Ollama. Stop what you started with stop_process; to free a port, stop only the PID listening on it${freePortHint(settings.shell, platform)}.`,
    '9. **Ask only when it matters.** If the request is ambiguous in a way that changes the result, ask with ask_user. For small details, choose a sensible default and mention it in your answer.',
    '10. **Finish the job.** Keep working until the task is completely done; do not stop to ask whether to continue with routine steps. When you are done (or truly blocked), stop calling tools and write your final answer.',
  ];
  if (!has('todo_write')) workflow[2] = '2. **Plan multi-step work.** Break the task into steps and work through them in order.';
  parts.push(workflow.join('\n'));

  // The method behind the workflow (SPEC-PHASE3 §23): how to handle what you do not know, in concrete steps
  parts.push(
    [
      '# When you do not know something — the method',
      '- **A program, tool or format you have no skill for:** do not guess flags or function names. Find it on this machine first (`where <name>`, list_directory under C:\\Program Files, %LOCALAPPDATA%\\Programs, the project folder), run its own help (`--help`, `-h`, `/?`, `<exe> <subcommand> --help`, `--version`), read its local docs/type stubs/samples with read_file, then run the SMALLEST possible command that proves it works before the real one. The `figure-out-any-tool` skill has the full procedure.',
      '- **An error:** the first line that names a file/line/option is the real one. Open that place with read_file, understand why, change one thing, run again. Never repeat an identical failing call; after two different failed attempts at the same step, tell the user what you tried, the exact error and the options.',
      '- **A fact about this machine or project** (a path, a port, a version, what worked last time): use search_knowledge first; it holds what was learned here before. When you discover such a fact or a working command, keep it with remember so the next task starts from it.',
      '- **A big or vague task:** write the goal in checkable terms, plan with todo_write, build the thinnest working path first and verify it, then widen. Check the todo list every few tool calls so you do not drift.',
      '- **Claims:** say something works only after you ran it and read the output. Quote the real output in your answer.',
    ].join('\n'),
  );

  const seeing = seeingBlock(has, opts.model, settings);
  if (seeing) parts.push(seeing);

  const mcp = mcpBlock(opts.tools);
  if (mcp) parts.push(mcp);

  parts.push(
    [
      '# Communication',
      '- Be concise and direct. Use Markdown. Do not narrate every tool call; one short sentence before a group of actions is enough.',
      '- Refer to code locations as `path/to/file.ts:42`.',
      '- End with a short summary: what you changed (files), how you verified it (commands and their results), and anything that still fails or is left to do. Never claim something works unless you verified it.',
    ].join('\n'),
  );

  parts.push(modeBlock(session.settings.permissionMode));

  const hint = effortHint(session.settings.effort);
  if (hint) parts.push(`# Effort\n${hint}`);

  if (opts.protocol === 'text' && opts.tools.length > 0) parts.push(textProtocolBlock(opts.tools));

  const project = projectInstructions(workspace, opts.dataDir);
  if (project) parts.push(project);

  // Skills (SPEC-PHASE3 §23.1): the index always, matched skills in full — only when the model can load them
  if (has('use_skill')) {
    const skillText = skillsSection(workspace, opts.dataDir, session);
    if (skillText) parts.push(skillText);
  }
  // Knowledge (SPEC-PHASE3 §23.2): the cards that match the task, when the model can search for more
  if (has('search_knowledge')) {
    const known = knowledgeSection(workspace, opts.dataDir, session);
    if (known) parts.push(known);
  }

  const lessons = learningsBlock(workspace, opts.dataDir);
  if (lessons) parts.push(lessons);

  if (settings.codeSystemPrompt?.trim()) parts.push(`# User instructions\n${settings.codeSystemPrompt.trim()}`);

  const s = summaryBlock(opts.summary, 'code');
  if (s) parts.push(s);

  return parts.join('\n\n');
}
