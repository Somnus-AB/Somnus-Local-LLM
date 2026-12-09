import { parseMcpToolName } from '../../../shared/mcp';
import type { ImageRef, ToolCall, ToolDisplay, ToolResultMessage } from '../../../shared/protocol';
import { shortUrl } from '../../state/devtoolsLogic';
import { firstLine, truncate } from './textUtils';

/**
 * One-line summaries for tool call rows (pure, unit-tested), e.g.
 * "Read `src/app.ts` · 120 lines", "Edited `src/app.ts` +3 −1", "Ran `npm test` [exit 0]",
 * "Typed `npm init` · in Terminal 1", "Opened `localhost:5173`", "Took a screenshot · localhost:5173 · 1280×800".
 */

export type ToolPhase =
  | 'running'
  | 'awaiting_approval'
  | 'awaiting_answer'
  | 'queued'
  | 'interrupted'
  | 'done';

export type BadgeTone = 'success' | 'danger' | 'warning' | 'muted' | 'accent';

export type ToolIconKey =
  | 'read'
  | 'write'
  | 'create'
  | 'edit'
  | 'list'
  | 'glob'
  | 'grep'
  | 'command'
  | 'process'
  | 'processOutput'
  | 'processStop'
  | 'processes'
  | 'http'
  | 'todos'
  | 'question'
  | 'terminal'
  | 'browser'
  | 'image'
  | 'screenshot'
  | 'screen'
  | 'mcp'
  | 'unknown';

export interface ToolSummary {
  icon: ToolIconKey;
  verb: string;
  target: string | null;
  /** 'code' → monospace chip; 'text' → plain prose */
  targetStyle: 'code' | 'text';
  meta: string | null;
  diffStat: { added: number; removed: number } | null;
  badge: { text: string; tone: BadgeTone } | null;
  durationMs: number | null;
}

type VerbForms = readonly [base: string, ing: string, past: string];
type VerbForm = 0 | 1 | 2;
type TerminalDisplay = Extract<ToolDisplay, { kind: 'terminal' }>;
type BrowserDisplay = Extract<ToolDisplay, { kind: 'browser' }>;

const TOOLS: Record<string, { icon: ToolIconKey; verbs: VerbForms }> = {
  read_file: { icon: 'read', verbs: ['Read', 'Reading', 'Read'] },
  write_file: { icon: 'write', verbs: ['Write', 'Writing', 'Wrote'] },
  edit_file: { icon: 'edit', verbs: ['Edit', 'Editing', 'Edited'] },
  list_directory: { icon: 'list', verbs: ['List', 'Listing', 'Listed'] },
  glob: { icon: 'glob', verbs: ['Find', 'Finding', 'Found'] },
  grep: { icon: 'grep', verbs: ['Search', 'Searching', 'Searched'] },
  run_command: { icon: 'command', verbs: ['Run', 'Running', 'Ran'] },
  start_process: { icon: 'process', verbs: ['Start', 'Starting', 'Started'] },
  read_process_output: { icon: 'processOutput', verbs: ['Read output of', 'Reading output of', 'Read output of'] },
  stop_process: { icon: 'processStop', verbs: ['Stop', 'Stopping', 'Stopped'] },
  list_processes: { icon: 'processes', verbs: ['List processes', 'Listing processes', 'Listed processes'] },
  http_request: { icon: 'http', verbs: ['Request', 'Requesting', 'Requested'] },
  todo_write: { icon: 'todos', verbs: ['Update todos', 'Updating todos', 'Updated todos'] },
  ask_user: { icon: 'question', verbs: ['Ask', 'Asking', 'Asked'] },
  terminal: { icon: 'terminal', verbs: ['Use terminal', 'Using terminal', 'Used terminal'] },
  browser: { icon: 'browser', verbs: ['Use browser', 'Using browser', 'Used browser'] },
  view_image: { icon: 'image', verbs: ['View image', 'Viewing image', 'Viewed image'] },
  take_screenshot: { icon: 'screenshot', verbs: ['Take a screenshot', 'Taking a screenshot', 'Took a screenshot'] },
};

const SCREEN_VERBS: VerbForms = ['Capture the screen', 'Capturing the screen', 'Captured the screen'];
const MCP_VERBS: VerbForms = ['Call', 'Calling', 'Called'];
const SCREEN_TARGETS = new Set(['screen', 'desktop', 'display']);

export function isKnownTool(name: string): boolean {
  return Object.prototype.hasOwnProperty.call(TOOLS, name);
}

function str(v: unknown): string | null {
  if (typeof v === 'string') return v;
  if (typeof v === 'number' || typeof v === 'boolean') return String(v);
  return null;
}

function num(v: unknown): number | null {
  if (typeof v === 'number' && Number.isFinite(v)) return v;
  if (typeof v === 'string' && v.trim() !== '' && Number.isFinite(Number(v))) return Number(v);
  return null;
}

function plural(n: number, one: string, many = one + 's'): string {
  return `${n} ${n === 1 ? one : many}`;
}

function oneLine(s: string): string {
  return s.replace(/\s+/g, ' ').trim();
}

function capitalize(s: string): string {
  return s ? s[0].toUpperCase() + s.slice(1) : s;
}

function shortModel(name: string): string {
  return name.replace(/:latest$/i, '');
}

/** Workspace-relative, forward-slash path for display (case-insensitive prefix match for Windows paths). */
export function displayPath(workspace: string | null, p: string): string {
  let s = p.trim().replace(/\\/g, '/');
  if (!s) return s;
  if (workspace) {
    const ws = workspace.trim().replace(/\\/g, '/').replace(/\/+$/, '');
    const windowsLike = /^[a-zA-Z]:/.test(ws) || ws.startsWith('//');
    const a = windowsLike ? s.toLowerCase() : s;
    const b = windowsLike ? ws.toLowerCase() : ws;
    if (b && (a === b || a === b + '/')) return '.';
    if (b && a.startsWith(b + '/')) s = s.slice(b.length + 1);
  }
  while (s.startsWith('./') && s.length > 2) s = s.slice(2);
  return s;
}

function dirLabel(path: string): string {
  if (!path || path === '.' || path === './') return './';
  return path.endsWith('/') ? path : path + '/';
}

function commandLabel(command: string): string {
  const lines = command.split(/\r?\n/).filter((l) => l.trim() !== '');
  if (lines.length === 0) return command.trim();
  return lines.length > 1 ? `${lines[0].trim()} …` : lines[0].trim();
}

function jsonTarget(args: Record<string, unknown>): string | null {
  let json = '';
  try {
    json = JSON.stringify(args);
  } catch {
    json = '';
  }
  return json && json !== '{}' ? truncate(json, 160) : null;
}

function exitBadge(exitCode: number | null, timedOut: boolean): ToolSummary['badge'] {
  if (timedOut) return { text: 'timed out', tone: 'warning' };
  if (exitCode === null) return null;
  return { text: `exit ${exitCode}`, tone: exitCode === 0 ? 'success' : 'danger' };
}

function processBadge(d: Extract<ToolDisplay, { kind: 'process' }>): ToolSummary['badge'] {
  switch (d.status) {
    case 'running':
      return { text: 'running', tone: 'success' };
    case 'killed':
      return { text: 'stopped', tone: 'muted' };
    case 'exited':
    default:
      if (d.exitCode !== null && d.exitCode !== 0) return { text: `exited ${d.exitCode}`, tone: 'danger' };
      return { text: 'exited', tone: 'muted' };
  }
}

function httpBadge(status: number | null): ToolSummary['badge'] {
  if (status === null) return { text: 'failed', tone: 'danger' };
  return { text: String(status), tone: status < 400 ? 'success' : 'danger' };
}

function todoMeta(todos: unknown): string | null {
  if (!Array.isArray(todos) || todos.length === 0) return null;
  const done = todos.filter((t) => t && typeof t === 'object' && (t as { status?: unknown }).status === 'completed').length;
  return `${done}/${todos.length} done`;
}

function readMeta(d: Extract<ToolDisplay, { kind: 'read' }> | null, content: string): string | null {
  if (d) {
    if (d.totalLines === 0) return 'empty';
    if (d.startLine <= 1 && d.endLine >= d.totalLines) return plural(d.totalLines, 'line');
    return `lines ${d.startLine}–${d.endLine} of ${d.totalLines}`;
  }
  if (/^\(file is empty\)/.test(content.trim())) return 'empty';
  const n = content.split('\n').filter((l) => /^\s*\d+\t/.test(l)).length;
  return n > 0 ? plural(n, 'line') : null;
}

// ───────────────────────────── images ─────────────────────────────

/**
 * Images to show for a tool result: the display's refs (image display / browser screenshot) filled in by the agent
 * loop, else `result.images`. Only refs with a URL.
 */
export function toolResultImages(result: ToolResultMessage | null | undefined): ImageRef[] {
  if (!result) return [];
  const d = result.display;
  let refs: readonly (ImageRef | null | undefined)[] = [];
  if (d?.kind === 'image' && Array.isArray(d.images) && d.images.length > 0) refs = d.images;
  else if (d?.kind === 'browser' && d.screenshot) refs = [d.screenshot];
  if (refs.length === 0 && Array.isArray(result.images)) refs = result.images;
  return refs.filter((r): r is ImageRef => !!r && typeof r.url === 'string' && r.url !== '');
}

function imageMeta(result: ToolResultMessage, extra: readonly (string | null)[]): string | null {
  const parts = extra.filter((p): p is string => !!p);
  const images = toolResultImages(result);
  const first = images[0];
  if (first?.width && first.height) parts.push(`${first.width}×${first.height}`);
  if (images.length > 1) parts.push(`${images.length} images`);
  const model = (result.imageDescriptions ?? []).find((d) => d && typeof d.model === 'string' && d.model)?.model;
  if (model) parts.push(`described by ${shortModel(model)}`);
  return parts.length > 0 ? parts.join(' · ') : null;
}

// ───────────────────────────── terminal ─────────────────────────────

const TERMINAL_VERBS: Record<TerminalActionKind, VerbForms> = {
  open: ['Open terminal', 'Opening terminal', 'Opened terminal'],
  run: ['Run', 'Running', 'Ran'],
  send: ['Type', 'Typing', 'Typed'],
  key: ['Press', 'Pressing', 'Pressed'],
  read: ['Read', 'Reading', 'Read'],
  close: ['Close', 'Closing', 'Closed'],
  list: ['List terminals', 'Listing terminals', 'Listed terminals'],
  other: ['Use terminal', 'Using terminal', 'Used terminal'],
};

const KEY_NAMES: Record<string, string> = {
  ctrl: 'Ctrl',
  control: 'Ctrl',
  alt: 'Alt',
  shift: 'Shift',
  meta: 'Meta',
  cmd: 'Cmd',
  esc: 'Esc',
  escape: 'Esc',
  enter: 'Enter',
  return: 'Enter',
  tab: 'Tab',
  up: 'Up',
  down: 'Down',
  left: 'Left',
  right: 'Right',
  backspace: 'Backspace',
  delete: 'Delete',
  space: 'Space',
};

/** "ctrl+c" → "Ctrl+C", "enter" → "Enter", "y" → "Y", "Control+A" → "Ctrl+A". */
export function formatKeyLabel(key: string): string {
  const trimmed = key.trim();
  if (trimmed === '+') return '+';
  const parts = trimmed
    .split('+')
    .map((p) => p.trim())
    .filter(Boolean);
  if (parts.length === 0) return trimmed;
  return parts
    .map((p) => KEY_NAMES[p.toLowerCase()] ?? (p.length === 1 ? p.toUpperCase() : capitalize(p)))
    .join('+');
}

export type TerminalActionKind = 'open' | 'run' | 'send' | 'key' | 'read' | 'close' | 'list' | 'other';

export interface TerminalAction {
  kind: TerminalActionKind;
  /** Terminal name ("Terminal 1"), or the id the model referred to */
  name: string | null;
  /** Command (run), typed text (send) or key label (key) */
  input: string | null;
}

/** What a `terminal` tool call did, from its display (after the result) or its arguments (while running). */
export function terminalAction(args: Record<string, unknown>, display: TerminalDisplay | null): TerminalAction {
  const raw = (display?.action || str(args.action) || '').trim().toLowerCase();
  const name = display?.name?.trim() || str(args.name)?.trim() || str(args.terminal_id)?.trim() || null;
  switch (raw) {
    case 'open': {
      const command = display ? display.input : str(args.command);
      return command && command.trim()
        ? { kind: 'run', name, input: commandLabel(command) }
        : { kind: 'open', name, input: null };
    }
    case 'send': {
      if (display) return { kind: 'send', name, input: display.input };
      const input = str(args.input);
      const key = str(args.key);
      if (input !== null && input !== '') {
        return { kind: 'send', name, input: `${oneLine(input)}${key ? ` + ${formatKeyLabel(key)}` : ''}` };
      }
      if (key) return { kind: 'key', name, input: formatKeyLabel(key) };
      return { kind: 'send', name, input: null };
    }
    case 'key': {
      const key = display?.input ?? str(args.key);
      return { kind: 'key', name, input: key ? formatKeyLabel(key) : null };
    }
    case 'read':
      return { kind: 'read', name, input: null };
    case 'close':
      return { kind: 'close', name, input: null };
    case 'list':
      return { kind: 'list', name: null, input: null };
    default:
      return { kind: 'other', name, input: null };
  }
}

/** Card headline for a terminal display: "Typed" `npm init` "in Terminal 1", "Pressed" `Ctrl+C`, "Opened Terminal 1". */
export function terminalHeadline(d: TerminalDisplay): { verb: string; code: string | null; context: string | null } {
  const info = terminalAction({}, d);
  switch (info.kind) {
    case 'run':
    case 'send':
    case 'key':
      return { verb: TERMINAL_VERBS[info.kind][2], code: info.input, context: info.name ? `in ${info.name}` : null };
    case 'open':
      return { verb: 'Opened', code: null, context: info.name ?? 'a terminal' };
    case 'read':
    case 'close':
      return { verb: TERMINAL_VERBS[info.kind][2], code: null, context: info.name };
    default:
      return { verb: d.action ? capitalize(d.action) : 'Used terminal', code: null, context: info.name };
  }
}

// ───────────────────────────── browser ─────────────────────────────

const BROWSER_VERBS: Record<string, VerbForms> = {
  open: ['Open', 'Opening', 'Opened'],
  snapshot: ['Read page', 'Reading page', 'Read page'],
  click: ['Click', 'Clicking', 'Clicked'],
  type: ['Type', 'Typing', 'Typed'],
  press: ['Press', 'Pressing', 'Pressed'],
  screenshot: ['Take a screenshot', 'Taking a screenshot', 'Took a screenshot'],
  console: ['Read console', 'Reading console', 'Read console'],
  eval: ['Run script', 'Running script', 'Ran script'],
  wait: ['Wait for', 'Waiting for', 'Waited for'],
  tabs: ['List tabs', 'Listing tabs', 'Listed tabs'],
  switch_tab: ['Switch to tab', 'Switching to tab', 'Switched to tab'],
  close_tab: ['Close tab', 'Closing tab', 'Closed tab'],
  close: ['Close browser', 'Closing browser', 'Closed browser'],
};

/** Browser action key: the tool action, with `tabs` split into tabs / switch_tab / close_tab. */
export function browserActionKey(args: Record<string, unknown>, display: BrowserDisplay | null): string {
  const action = (display?.action || str(args.action) || '').trim().toLowerCase();
  if (action === 'tabs') {
    const tabAction = (str(args.tab_action) ?? '').trim().toLowerCase();
    if (tabAction === 'switch') return 'switch_tab';
    if (tabAction === 'close') return 'close_tab';
    return 'tabs';
  }
  return action;
}

export function browserVerb(actionKey: string, form: VerbForm): string | null {
  const forms = BROWSER_VERBS[actionKey];
  return forms ? forms[form] : null;
}

/** Past-tense label for a browser display ("Opened", "Took a screenshot", "Read console"). */
export function browserHeadline(d: BrowserDisplay): string {
  return browserVerb(browserActionKey({}, d), 2) ?? (d.action ? capitalize(d.action) : 'Used browser');
}

/** The element a browser action targets: `“Add”`, `button “Save”`, `#email`, `(120, 48)`. */
function elementTarget(args: Record<string, unknown>, includeText: boolean): { text: string; style: 'code' | 'text' } | null {
  const quote = (s: string) => `“${truncate(oneLine(s), 80)}”`;
  const text = includeText ? str(args.text) : null;
  if (text && text.trim()) return { text: quote(text), style: 'text' };
  const role = str(args.role)?.trim() || null;
  const name = str(args.name)?.trim() || null;
  if (role && name) return { text: `${role} ${quote(name)}`, style: 'text' };
  const label = str(args.label)?.trim() || str(args.placeholder)?.trim() || null;
  if (label) return { text: quote(label), style: 'text' };
  if (name) return { text: quote(name), style: 'text' };
  const selector = str(args.selector)?.trim() || null;
  if (selector) return { text: truncate(selector, 120), style: 'code' };
  const x = num(args.x);
  const y = num(args.y);
  if (x !== null && y !== null) return { text: `(${Math.round(x)}, ${Math.round(y)})`, style: 'code' };
  return role ? { text: role, style: 'text' } : null;
}

// ───────────────────────────── summary ─────────────────────────────

export function summarizeTool(
  call: ToolCall,
  result: ToolResultMessage | null,
  phase: ToolPhase,
  workspace: string | null,
): ToolSummary {
  const args = call.arguments ?? {};
  const known = TOOLS[call.name];
  const display = result?.display ?? null;
  const status = result?.status ?? null;

  const summary: ToolSummary = {
    icon: known?.icon ?? 'unknown',
    verb: call.name,
    target: null,
    targetStyle: 'code',
    meta: null,
    diffStat: null,
    badge: null,
    durationMs: null,
  };

  // ── verb form by phase / result status
  let form: VerbForm = 0;
  if (phase === 'running' || phase === 'awaiting_answer') form = 1;
  else if (phase === 'done' && status === 'ok') form = 2;
  const verbs = known?.verbs;
  if (verbs) summary.verb = verbs[form];

  // ── MCP tools (`<server>__<tool>`, SPEC-PHASE3 §16): "Called polymarket_paper_desk · get_market_state"
  const mcp = known ? null : parseMcpToolName(call.name);
  if (mcp) {
    summary.icon = 'mcp';
    summary.verb = `${MCP_VERBS[form]} ${mcp.server}`;
    summary.target = mcp.tool;
    if (Object.keys(args).length) summary.meta = jsonTarget(args);
  }

  // ── targets (independent of phase)
  const pathArg = str(args.path);
  switch (call.name) {
    case 'read_file':
    case 'write_file':
    case 'edit_file': {
      const p = display && (display.kind === 'read' || display.kind === 'diff') ? display.path : pathArg;
      summary.target = p ? displayPath(workspace, p) : null;
      break;
    }
    case 'list_directory': {
      const p = display?.kind === 'list' ? display.path : (pathArg ?? '.');
      summary.target = dirLabel(displayPath(workspace, p));
      break;
    }
    case 'glob':
    case 'grep':
      summary.target = str(args.pattern);
      break;
    case 'run_command':
    case 'start_process': {
      const c = display?.kind === 'command' || display?.kind === 'process' ? display.command : str(args.command);
      summary.target = c ? commandLabel(c) : null;
      break;
    }
    case 'read_process_output':
    case 'stop_process':
      summary.target = display?.kind === 'process' ? display.processId : str(args.process_id);
      break;
    case 'http_request': {
      const method = (display?.kind === 'http' ? display.method : (str(args.method) ?? 'GET')).toUpperCase();
      summary.verb = method;
      summary.target = display?.kind === 'http' ? display.url : str(args.url);
      break;
    }
    case 'ask_user': {
      const q = display?.kind === 'question' ? display.question : str(args.question);
      summary.target = q ? truncate(q.replace(/\s+/g, ' ').trim(), 160) : null;
      summary.targetStyle = 'text';
      break;
    }
    case 'todo_write':
    case 'list_processes':
      break;
    case 'terminal': {
      const info = terminalAction(args, display?.kind === 'terminal' ? display : null);
      summary.verb = TERMINAL_VERBS[info.kind][form];
      switch (info.kind) {
        case 'run':
        case 'send':
        case 'key':
          summary.target = info.input ? truncate(info.input, 160) : null;
          summary.meta = info.name ? `in ${info.name}` : null;
          break;
        case 'open':
          summary.meta = info.name;
          break;
        case 'read':
        case 'close':
          summary.target = info.name;
          summary.targetStyle = 'text';
          break;
        case 'list':
          break;
        default:
          summary.target = jsonTarget(args);
          break;
      }
      break;
    }
    case 'browser': {
      const bd = display?.kind === 'browser' ? display : null;
      const key = browserActionKey(args, bd);
      const verb = browserVerb(key, form);
      if (verb) summary.verb = verb;
      switch (key) {
        case 'open': {
          const url = bd?.url || str(args.url);
          summary.target = url ? shortUrl(url, 80) : null;
          break;
        }
        case 'click': {
          const t = elementTarget(args, true);
          if (t) {
            summary.target = t.text;
            summary.targetStyle = t.style;
          }
          break;
        }
        case 'type': {
          const text = str(args.text);
          summary.target = text !== null ? truncate(oneLine(text), 80) : null;
          const into = elementTarget(args, false);
          const parts = [into ? `into ${into.text}` : null, args.submit === true ? 'then Enter' : null].filter(Boolean);
          summary.meta = parts.length > 0 ? parts.join(', ') : null;
          break;
        }
        case 'press': {
          const k = str(args.key);
          summary.target = k ? formatKeyLabel(k) : null;
          break;
        }
        case 'eval': {
          const script = str(args.script);
          summary.target = script ? truncate(oneLine(script), 80) : null;
          break;
        }
        case 'wait': {
          const t = str(args.text);
          if (t && t.trim()) {
            summary.target = `“${truncate(oneLine(t), 80)}”`;
            summary.targetStyle = 'text';
          } else {
            const selector = str(args.selector);
            summary.target = selector ? truncate(selector, 120) : null;
          }
          break;
        }
        case 'switch_tab':
        case 'close_tab': {
          const i = num(args.index);
          summary.target = i !== null ? `#${i}` : null;
          break;
        }
        case 'snapshot':
        case 'screenshot':
        case 'console':
        case 'tabs':
        case 'close':
          break;
        default:
          summary.target = jsonTarget(args);
          break;
      }
      break;
    }
    case 'view_image': {
      const p = pathArg ?? (display?.kind === 'image' ? display.caption : null);
      summary.target = p ? displayPath(workspace, p) : null;
      break;
    }
    case 'take_screenshot':
      if (SCREEN_TARGETS.has((str(args.target) ?? '').trim().toLowerCase())) {
        summary.icon = 'screen';
        summary.verb = SCREEN_VERBS[form];
      }
      break;
    default:
      summary.target = jsonTarget(args);
      break;
  }

  // ── phase badges for calls without a result
  if (phase !== 'done') {
    switch (phase) {
      case 'awaiting_approval':
        summary.badge = { text: 'Awaiting approval', tone: 'warning' };
        break;
      case 'awaiting_answer':
        summary.badge = { text: 'Waiting for answer', tone: 'accent' };
        break;
      case 'queued':
        summary.badge = { text: 'Queued', tone: 'muted' };
        break;
      case 'interrupted':
        summary.badge = { text: 'Interrupted', tone: 'muted' };
        break;
      default:
        break;
    }
    if (call.name === 'todo_write') summary.meta = todoMeta(args.todos);
    return summary;
  }

  if (!result) return summary;
  summary.durationMs = result.durationMs;

  if (status === 'denied') {
    summary.badge = { text: 'Denied', tone: 'muted' };
    return summary;
  }
  if (status === 'aborted') {
    summary.badge = { text: 'Interrupted', tone: 'muted' };
    return summary;
  }

  // ── tool specific meta for ok / error results
  switch (call.name) {
    case 'read_file':
      if (status === 'ok') summary.meta = readMeta(display?.kind === 'read' ? display : null, result.content);
      break;
    case 'write_file':
    case 'edit_file':
      if (display?.kind === 'diff') {
        if (status === 'ok' && display.created) {
          summary.verb = 'Created';
          summary.icon = 'create';
          summary.meta = plural(display.added, 'line');
        } else {
          if (status === 'ok' && call.name === 'write_file') summary.verb = 'Updated';
          summary.diffStat = { added: display.added, removed: display.removed };
        }
      }
      break;
    case 'list_directory':
      if (display?.kind === 'list') summary.meta = `${display.count}${display.truncated ? '+' : ''} ${display.count === 1 && !display.truncated ? 'entry' : 'entries'}`;
      break;
    case 'glob':
      if (display?.kind === 'list') {
        summary.meta = `${display.count}${display.truncated ? '+' : ''} ${display.count === 1 && !display.truncated ? 'file' : 'files'}`;
        const where = display.path && display.path !== '.' ? displayPath(workspace, display.path) : null;
        if (where) summary.meta += ` in ${dirLabel(where)}`;
      }
      break;
    case 'grep':
      if (display?.kind === 'search') {
        const m = `${display.matches}${display.truncated ? '+' : ''} ${display.matches === 1 && !display.truncated ? 'match' : 'matches'}`;
        summary.meta = display.files > 1 ? `${m} in ${display.files} files` : m;
      }
      break;
    case 'run_command':
      if (display?.kind === 'command') {
        summary.verb = verbs ? verbs[2] : summary.verb;
        summary.badge = exitBadge(display.exitCode, display.timedOut);
        summary.durationMs = display.durationMs;
        if (status === 'error' && !summary.badge) summary.badge = { text: 'Failed', tone: 'danger' };
        return summary;
      }
      break;
    case 'start_process':
    case 'read_process_output':
    case 'stop_process':
      if (display?.kind === 'process') {
        if (verbs) summary.verb = verbs[2];
        summary.badge = processBadge(display);
        if (call.name === 'start_process') summary.meta = display.processId;
        else if (display.name && display.name !== display.processId) summary.meta = display.name;
        if (status === 'error' && summary.badge?.tone !== 'danger') summary.badge = { text: 'Failed', tone: 'danger' };
        return summary;
      }
      break;
    case 'list_processes':
      if (status === 'ok') {
        const n = result.content.split('\n').filter((l) => /^\s*p\d+\b/.test(l)).length;
        if (n > 0) summary.meta = plural(n, 'process', 'processes');
      }
      break;
    case 'http_request':
      if (display?.kind === 'http') {
        summary.badge = httpBadge(display.status);
        summary.durationMs = display.durationMs;
        if (display.contentType) summary.meta = display.contentType.split(';')[0].trim();
        return summary;
      }
      break;
    case 'todo_write':
      summary.meta = todoMeta(display?.kind === 'todos' ? display.todos : args.todos);
      break;
    case 'ask_user':
      if (display?.kind === 'question' && display.answer) summary.meta = `“${truncate(display.answer.replace(/\s+/g, ' '), 80)}”`;
      else if (status === 'ok') {
        const m = /^User answered:\s*([\s\S]*)$/.exec(result.content.trim());
        if (m && m[1]) summary.meta = `“${truncate(m[1].replace(/\s+/g, ' '), 80)}”`;
      }
      break;
    case 'browser':
      if (status === 'ok' && display?.kind === 'browser') {
        const key = browserActionKey(args, display);
        const errors = display.consoleErrors > 0 ? plural(display.consoleErrors, 'error') : null;
        const errorBadge: ToolSummary['badge'] = errors
          ? { text: plural(display.consoleErrors, 'console error'), tone: 'danger' }
          : null;
        if (key === 'console') {
          summary.meta = errors ?? 'no errors';
        } else if (key === 'open') {
          if (display.title) summary.meta = truncate(oneLine(display.title), 60);
          summary.badge = errorBadge;
        } else if (key === 'screenshot') {
          summary.meta = imageMeta(result, [display.url ? shortUrl(display.url, 60) : null]);
          summary.badge = errorBadge;
        } else if (key === 'snapshot') {
          summary.meta = display.url ? shortUrl(display.url, 60) : null;
          summary.badge = errorBadge;
        }
      }
      break;
    case 'view_image':
      if (status === 'ok') summary.meta = imageMeta(result, []);
      break;
    case 'take_screenshot':
      if (status === 'ok') {
        const first = toolResultImages(result)[0];
        const where = first?.source === 'browser' && first.origin ? shortUrl(first.origin, 60) : null;
        summary.meta = imageMeta(result, [where, args.full_page === true ? 'full page' : null]);
      }
      break;
    default:
      break;
  }

  if (status === 'error') {
    summary.badge = { text: 'Failed', tone: 'danger' };
    const line = firstLine(result.content, 100);
    if (line) summary.meta = line;
  }
  return summary;
}
