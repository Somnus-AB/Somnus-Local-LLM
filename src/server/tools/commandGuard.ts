import { spawn } from 'node:child_process';
import path from 'node:path';
import type { GlobalSettings } from '../../shared/protocol';

/**
 * Self-protection command guard (SPEC-PHASE3 §1.1).
 *
 * `checkCommandSafety` refuses commands that would kill Somnus itself (node/electron/…), the Ollama server, or
 * one of Somnus's ancestor processes, and a few machine-wrecking commands (shutdown, formatting a drive, deleting
 * a drive root or the home directory). It runs in *every* permission mode — including bypass/YOLO — before a command
 * is executed, so a blocked command never runs and never even asks for permission.
 *
 * It is deliberately tolerant of aliases and abbreviations (Stop-Process/spps/kill, taskkill/wmic, killall/pkill) so
 * the model can't sneak the same action past the guard by spelling it differently, while allowing the safe forms the
 * reason text points at (stop a specific PID, free a port by its owning PID).
 */

export type ShellKind = GlobalSettings['shell'];

export interface CommandGuardContext {
  shell: ShellKind;
  /** PID of LocalClaude, its ancestors and the Ollama server (from getProtectedPids). */
  protectedPids: number[];
}

export type CommandSafety = { ok: true } | { ok: false; reason: string };

/** Base image names (no extension) that must never be killed by name. */
const PROTECTED_IMAGE_NAMES = new Set([
  'node',
  'electron',
  'ollama',
  'ollama app',
  'powershell',
  'pwsh',
  'cmd',
  'conhost',
  'explorer',
  'localclaude',
]);

const REASON_KILL =
  'Blocked: this would also kill Somnus itself (node.exe) or Ollama. Stop only processes you started with ' +
  'stop_process, or free a port by stopping the PID that listens on it: `Get-NetTCPConnection -LocalPort 3000 ' +
  '-State Listen | Select-Object -ExpandProperty OwningProcess` then `Stop-Process -Id <pid>`.';

const REASON_SHUTDOWN =
  'Blocked: this would shut down, restart or log off the machine, which would kill Somnus and Ollama. ' +
  'Stop only the specific process you started with stop_process.';

const REASON_DESTRUCTIVE =
  'Blocked: this would delete a drive root or your home directory. Delete only specific files or folders inside the ' +
  'project (use a path relative to the project root).';

const REASON_FORMAT =
  'Blocked: this would format a disk. Somnus never formats drives; work only with files inside the project.';

const ok: CommandSafety = { ok: true };

// ───────────────────────────── tokenizing ─────────────────────────────

/** Split a command line into tokens, keeping quoted spans as one token (quotes stripped). */
function tokenize(command: string): string[] {
  const tokens: string[] = [];
  const re = /"([^"]*)"|'([^']*)'|(\S+)/g;
  let m: RegExpExecArray | null;
  while ((m = re.exec(command))) tokens.push(m[1] ?? m[2] ?? m[3] ?? '');
  return tokens;
}

/** Strip surrounding quotes, a path prefix, and a Windows executable extension; lowercase the result. */
function normalizeImageName(raw: string): string {
  let n = raw.trim().replace(/^["']|["']$/g, '');
  n = n.replace(/^.*[\\/]/, '');
  n = n.replace(/\.(?:exe|cmd|bat|com|ps1)$/i, '');
  return n.toLowerCase();
}

function matchesProtectedName(raw: string): boolean {
  const n = normalizeImageName(raw);
  if (!n) return false;
  if (PROTECTED_IMAGE_NAMES.has(n)) return true;
  // wildcards: a pattern like n* / node* / * that could match a protected image
  if (/[*?]/.test(n)) {
    const re = wildcardToRegExp(n);
    for (const p of PROTECTED_IMAGE_NAMES) if (re.test(p)) return true;
  }
  return false;
}

function wildcardToRegExp(pattern: string): RegExp {
  const escaped = pattern.replace(/[.+^${}()|[\]\\]/g, '\\$&').replace(/\*/g, '.*').replace(/\?/g, '.');
  return new RegExp(`^${escaped}$`, 'i');
}

/** Index of the leading command token, skipping env-variable assignments (VAR=value) and sudo. */
function leadingCommandIndex(tokens: string[]): number {
  let i = 0;
  while (i < tokens.length) {
    const t = tokens[i];
    if (/^[A-Za-z_][A-Za-z0-9_]*=/.test(t)) {
      i++;
      continue;
    }
    if (t.toLowerCase() === 'sudo' || t.toLowerCase() === 'command') {
      i++;
      continue;
    }
    break;
  }
  return i;
}

/** Leading command of a pipeline stage, normalized (path/extension stripped, lowercased). Handles sudo / env-prefix / call-operator. */
function stageCommand(stage: string): string {
  let s = stage.trim();
  if (!s) return '';
  // strip an opening subexpression / group so "(Get-Process …)" and "{ … }" are recognised
  s = s.replace(/^[(&]+\s*/, '');
  const tokens = tokenize(s);
  const first = tokens[leadingCommandIndex(tokens)] ?? '';
  return normalizeImageName(first);
}

/** Argument tokens of a pipeline stage (everything after the leading command token). */
function stageArgTokens(stage: string): string[] {
  const s = stage.trim().replace(/^[(&]+\s*/, '');
  const tokens = tokenize(s);
  return tokens.slice(leadingCommandIndex(tokens) + 1);
}

/** Split a command line into statements on ; && || newline and standalone &. Pipes (|) stay inside a statement. */
function splitStatements(command: string): string[] {
  const parts: string[] = [];
  let buf = '';
  let quote: string | null = null;
  for (let i = 0; i < command.length; i++) {
    const c = command[i];
    const next = command[i + 1];
    if (quote) {
      buf += c;
      if (c === quote) quote = null;
      continue;
    }
    if (c === '"' || c === "'") {
      quote = c;
      buf += c;
      continue;
    }
    if (c === '\n' || c === '\r' || c === ';') {
      parts.push(buf);
      buf = '';
      continue;
    }
    if ((c === '&' || c === '|') && next === c) {
      parts.push(buf);
      buf = '';
      i++;
      continue;
    }
    if (c === '&') {
      // standalone & (background / cmd sequence separator)
      parts.push(buf);
      buf = '';
      continue;
    }
    buf += c;
  }
  parts.push(buf);
  return parts.map((p) => p.trim()).filter(Boolean);
}

/** Split a statement into pipeline stages on a single | (|| was already split away by splitStatements). */
function splitStages(statement: string): string[] {
  const stages: string[] = [];
  let buf = '';
  let quote: string | null = null;
  let depth = 0;
  for (let i = 0; i < statement.length; i++) {
    const c = statement[i];
    if (quote) {
      buf += c;
      if (c === quote) quote = null;
      continue;
    }
    if (c === '"' || c === "'") {
      quote = c;
      buf += c;
      continue;
    }
    if (c === '(' || c === '{') depth++;
    else if (c === ')' || c === '}') depth = Math.max(0, depth - 1);
    if (c === '|' && depth === 0) {
      stages.push(buf);
      buf = '';
      continue;
    }
    buf += c;
  }
  stages.push(buf);
  return stages.map((s) => s.trim());
}

// ───────────────────────────── selectors ─────────────────────────────

interface ProcessSelector {
  names: string[];
  ids: number[];
  /** a positional / -Name selector was present */
  hasName: boolean;
  /** an -Id selector was present */
  hasId: boolean;
}

/** Parse the arguments of a Stop-Process / kill / Get-Process stage into the names and ids it targets. */
function parseSelector(argTokens: string[], opts: { posixKill?: boolean } = {}): ProcessSelector {
  const names: string[] = [];
  const ids: number[] = [];
  let hasName = false;
  let hasId = false;
  for (let i = 0; i < argTokens.length; i++) {
    const tok = argTokens[i];
    const low = tok.toLowerCase();
    if (low === '-name' || low === '-n' || low === '-processname') {
      hasName = true;
      const val = argTokens[++i];
      if (val !== undefined) for (const v of splitList(val)) names.push(v);
      // a following bare comma-continued list
      while (i + 1 < argTokens.length && argTokens[i].endsWith(',')) {
        for (const v of splitList(argTokens[++i])) names.push(v);
      }
      continue;
    }
    if (low === '-id' || low === '-pid') {
      hasId = true;
      const val = argTokens[++i];
      if (val !== undefined) for (const v of splitList(val)) pushInt(ids, v);
      while (i + 1 < argTokens.length && argTokens[i].endsWith(',')) {
        for (const v of splitList(argTokens[++i])) pushInt(ids, v);
      }
      continue;
    }
    if (tok.startsWith('-')) {
      // posix kill signal like -9 / -SIGKILL / -s / other flags: ignore
      continue;
    }
    // positional value
    if (/^\d+$/.test(tok.replace(/,/g, ''))) {
      hasId = true;
      for (const v of splitList(tok)) pushInt(ids, v);
    } else if (!opts.posixKill) {
      // PowerShell Stop-Process / Get-Process positional name (Get-Process node)
      hasName = true;
      names.push(tok.replace(/,$/, ''));
    }
  }
  return { names, ids, hasName, hasId };
}

function splitList(value: string): string[] {
  return value
    .split(',')
    .map((v) => v.trim())
    .filter(Boolean);
}

function pushInt(target: number[], value: string): void {
  const n = Number(value.replace(/[^\d]/g, ''));
  if (Number.isInteger(n) && n > 0) target.push(n);
}

function anyProtectedName(names: string[]): boolean {
  return names.some((n) => matchesProtectedName(n));
}

function anyProtectedPid(ids: number[], protectedPids: Set<number>): boolean {
  return ids.some((id) => protectedPids.has(id));
}

// ───────────────────────────── statement analysis ─────────────────────────────

const KILL_VERBS = new Set(['stop-process', 'spps', 'kill']);
const GET_PROCESS_VERBS = new Set(['get-process', 'gps', 'ps']);

function analyzeStatement(statement: string, protectedPids: Set<number>, shell: ShellKind): string | null {
  const stages = splitStages(statement);
  const commands = stages.map(stageCommand);
  const lower = statement.toLowerCase();

  // ── machine-wrecking commands ──
  for (const cmd of commands) {
    if (cmd === 'shutdown' || cmd === 'restart-computer' || cmd === 'stop-computer' || cmd === 'logoff' || cmd === 'restart') {
      // `shutdown /a` aborts a pending shutdown — harmless, allow it.
      if (cmd === 'shutdown' && /(?:^|\s)(?:\/a\b|-a\b|--abort\b)/i.test(statement)) continue;
      return REASON_SHUTDOWN;
    }
  }
  if (commands.includes('format') && /\bformat\b[^\n]*?(?:[a-z]:|\/fs[:=]|\/q\b|\/x\b|-force\b)/i.test(statement)) {
    return REASON_FORMAT;
  }
  if (isDestructiveRemoveOfRoot(stages, commands)) return REASON_DESTRUCTIVE;

  // ── taskkill ──
  if (commands.includes('taskkill')) {
    let m: RegExpExecArray | null;
    const imRe = /\/im\s*[:=]?\s*("[^"]+"|'[^']+'|\S+)/gi;
    while ((m = imRe.exec(statement))) {
      if (matchesProtectedName(m[1])) return REASON_KILL;
    }
    const pidRe = /\/pid\s*[:=]?\s*(\d+)/gi;
    while ((m = pidRe.exec(statement))) {
      if (protectedPids.has(Number(m[1]))) return REASON_KILL;
    }
  }

  // ── wmic process ... delete / call terminate ──
  if (commands.includes('wmic') && /\bprocess\b/i.test(lower) && /\b(?:delete|terminate)\b/i.test(lower)) {
    let m: RegExpExecArray | null;
    const nameRe = /name\s*(?:=|like)\s*['"]?([^'")\s]+)['"]?/gi;
    let sawFilter = false;
    while ((m = nameRe.exec(statement))) {
      sawFilter = true;
      if (matchesProtectedName(m[1])) return REASON_KILL;
    }
    const pidRe = /(?:processid|handle)\s*=\s*['"]?(\d+)/gi;
    while ((m = pidRe.exec(statement))) {
      sawFilter = true;
      if (protectedPids.has(Number(m[1]))) return REASON_KILL;
    }
    // `wmic process ... delete` with no where-filter kills everything → would hit protected processes
    if (!sawFilter && !/\bwhere\b/i.test(lower)) return REASON_KILL;
  }

  // ── killall <name> (posix / mac) ──
  for (let i = 0; i < stages.length; i++) {
    if (commands[i] !== 'killall') continue;
    const args = stageArgTokens(stages[i]).filter((t) => !t.startsWith('-'));
    if (anyProtectedName(args)) return REASON_KILL;
  }

  // ── pkill [-f] <pattern> ──
  for (let i = 0; i < stages.length; i++) {
    if (commands[i] !== 'pkill') continue;
    const args = stageArgTokens(stages[i]).filter((t) => !t.startsWith('-'));
    for (const arg of args) {
      if (patternHitsProtected(arg)) return REASON_KILL;
    }
  }

  // ── Stop-Process / spps / kill <selector> ──
  for (let i = 0; i < stages.length; i++) {
    const cmd = commands[i];
    if (!KILL_VERBS.has(cmd)) continue;
    // POSIX `kill` takes PIDs, not names; PowerShell `kill` is an alias for Stop-Process (accepts -Name).
    const posixKill = cmd === 'kill' && shell !== 'powershell';
    const selector = parseSelector(stageArgTokens(stages[i]), { posixKill });
    if (anyProtectedName(selector.names)) return REASON_KILL;
    if (anyProtectedPid(selector.ids, protectedPids)) return REASON_KILL;
  }

  // ── Get-Process … | (Stop-Process | kill | %{ $_.Kill() }) ── or (Get-Process …).Kill() ──
  const pipelineKiller = stages.some((_s, i) => i > 0 && KILL_VERBS.has(commands[i]));
  const methodKill = /\.kill\(\s*\)/i.test(statement);
  if (pipelineKiller || methodKill) {
    const selectors: ProcessSelector[] = [];
    for (let i = 0; i < stages.length; i++) {
      if (!GET_PROCESS_VERBS.has(commands[i])) continue;
      selectors.push(parseSelector(stageArgTokens(stages[i])));
    }
    // Get-Process embedded in a subexpression, e.g. (Get-Process node).Kill() or Stop-Process -InputObject (Get-Process node)
    let gm: RegExpExecArray | null;
    const embedded = /\b(?:get-process|gps)\b\s+((?:-(?:name|n)\s+)?["']?[^)|;\n]+)/gi;
    while ((gm = embedded.exec(statement))) {
      selectors.push(parseSelector(tokenize(gm[1])));
    }
    if (selectors.length) {
      const idFiltered = collectIdFilters(statement);
      const combined: ProcessSelector = {
        names: selectors.flatMap((s) => s.names),
        ids: selectors.flatMap((s) => s.ids).concat(idFiltered.ids),
        hasName: selectors.some((s) => s.hasName),
        hasId: selectors.some((s) => s.hasId) || idFiltered.hasId,
      };
      if (anyProtectedName(combined.names)) return REASON_KILL;
      if (anyProtectedPid(combined.ids, protectedPids)) return REASON_KILL;
      const portFiltered = /\bget-nettcpconnection\b/i.test(lower) || /-localport\b/i.test(lower) || /owningprocess/i.test(lower);
      // Unfiltered `Get-Process | Stop-Process` would kill every process (including LocalClaude / Ollama).
      if (!combined.hasName && !combined.hasId && !portFiltered) return REASON_KILL;
    }
  }

  return null;
}

/** Where-Object / -Id filters that pin a pipeline to specific PIDs. */
function collectIdFilters(statement: string): { ids: number[]; hasId: boolean } {
  const ids: number[] = [];
  let hasId = false;
  let m: RegExpExecArray | null;
  const re = /\$_\.(?:id|owningprocess)\s*-(?:eq|in|contains|le|ge|lt|gt)\s*@?\(?\s*([\d,\s]+)/gi;
  while ((m = re.exec(statement))) {
    hasId = true;
    for (const v of splitList(m[1])) pushInt(ids, v);
  }
  return { ids, hasId };
}

/** True when the pattern given to pkill would match a protected image name (word-boundary heuristic). */
function patternHitsProtected(pattern: string): boolean {
  if (matchesProtectedName(pattern)) return true;
  const lowered = pattern.toLowerCase();
  for (const name of PROTECTED_IMAGE_NAMES) {
    if (name.includes(' ')) {
      if (lowered.includes(name)) return true;
      continue;
    }
    if (new RegExp(`\\b${name}\\b`).test(lowered)) return true;
  }
  return false;
}

// ───────────────────────────── destructive deletes ─────────────────────────────

const REMOVE_COMMANDS = new Set(['rm', 'del', 'erase', 'rmdir', 'rd', 'remove-item', 'ri', 'rmi', 'rimraf', 'remove-itemproperty']);

function isDestructiveRemoveOfRoot(stages: string[], commands: string[]): boolean {
  for (let i = 0; i < stages.length; i++) {
    const cmd = commands[i];
    if (!REMOVE_COMMANDS.has(cmd)) continue;
    const tokens = stageArgTokens(stages[i]);
    const recursive =
      cmd === 'rmdir' ||
      cmd === 'rd' ||
      tokens.some((t) => /^-(?:r|rf|fr|rrf|recurse|force)$/i.test(t) || /^-[a-z]*r[a-z]*$/i.test(t) || /^\/s$/i.test(t));
    // Exclude PowerShell/rm flags (-Recurse) and cmd-style switches (/s, /q, /fs) but keep the POSIX root path "/".
    const targets = tokens.filter((t) => !t.startsWith('-') && !/^\/[a-z?]/i.test(t));
    for (const target of targets) {
      if (isRootTarget(target)) {
        // rm -rf ~ needs the recursion flag; a bare `del C:\` on Windows is already destructive of a root
        if (recursive || isDriveRoot(target)) return true;
      }
    }
  }
  return false;
}

function isRootTarget(raw: string): boolean {
  const t = raw.trim().replace(/^["']|["']$/g, '');
  if (!t) return false;
  if (t === '/' || t === '/*' || t === '/.') return true;
  if (t === '~' || t === '~/' || t === '~\\' || t === '~/*' || t === '~/.') return true;
  if (/^\$HOME(?:[/\\*]*)?$/i.test(t)) return true;
  if (/^\$env:(?:USERPROFILE|HOMEPATH|SystemDrive|SystemRoot|windir)\b/i.test(t)) return true;
  if (/^%(?:USERPROFILE|HOMEPATH|SYSTEMDRIVE|SYSTEMROOT|WINDIR)%/i.test(t)) return true;
  if (isDriveRoot(t)) return true;
  // C:\Users (the profiles root) or the current user's profile root
  if (/^[a-z]:[\\/]users[\\/]?$/i.test(t)) return true;
  return false;
}

function isDriveRoot(raw: string): boolean {
  const t = raw.trim().replace(/^["']|["']$/g, '');
  return /^[a-z]:[\\/]?\*?$/i.test(t);
}

// ───────────────────────────── public API ─────────────────────────────

export function checkCommandSafety(command: string, ctx: CommandGuardContext): CommandSafety {
  if (typeof command !== 'string' || !command.trim()) return ok;
  const protectedPids = new Set<number>((ctx?.protectedPids ?? []).filter((n) => Number.isInteger(n) && n > 0));
  const shell: ShellKind = ctx?.shell ?? (process.platform === 'win32' ? 'powershell' : 'bash');
  try {
    for (const statement of splitStatements(command)) {
      const reason = analyzeStatement(statement, protectedPids, shell);
      if (reason) return { ok: false, reason };
    }
  } catch {
    // A parser hiccup must not block ordinary work; the name-based blocks above cover the dangerous forms.
    return ok;
  }
  return ok;
}

// ───────────────────────────── protected pids ─────────────────────────────

const PID_CACHE_MS = 30_000;
const PID_QUERY_TIMEOUT_MS = 4000;

let cache: { at: number; pids: number[] } | null = null;
let inflight: Promise<number[]> | null = null;
let lastKnown: number[] = [process.pid];

/** Synchronous best-effort protected-pid list (last computed value), for permissionTarget precomputation. */
export function cachedProtectedPids(): number[] {
  return lastKnown;
}

/** For tests: forget the cached pid list so the next call recomputes. */
export function resetProtectedPidsCache(): void {
  cache = null;
  inflight = null;
  lastKnown = [process.pid];
}

/**
 * PIDs LocalClaude must never let a command kill: its own process, every ancestor up the parent chain, and the Ollama
 * server processes. Cached for 30 s; failures fall back to the last good value (at least this process).
 */
export function getProtectedPids(): Promise<number[]> {
  const now = Date.now();
  if (cache && now - cache.at < PID_CACHE_MS) return Promise.resolve(cache.pids);
  if (inflight) return inflight;
  inflight = computeProtectedPids()
    .then((pids) => {
      const uniq = unique([process.pid, ...pids]);
      cache = { at: Date.now(), pids: uniq };
      lastKnown = uniq;
      inflight = null;
      return uniq;
    })
    .catch(() => {
      inflight = null;
      return cache?.pids ?? lastKnown;
    });
  return inflight;
}

function unique(values: number[]): number[] {
  return [...new Set(values.filter((n) => Number.isInteger(n) && n > 0))];
}

interface ProcRow {
  pid: number;
  ppid: number;
  name: string;
}

async function computeProtectedPids(): Promise<number[]> {
  const rows = await listProcesses();
  const byId = new Map<number, ProcRow>();
  for (const row of rows) byId.set(row.pid, row);

  const result = new Set<number>([process.pid]);

  // ancestor chain
  let cur = byId.get(process.pid)?.ppid ?? 0;
  for (let depth = 0; depth < 64 && cur && !result.has(cur); depth++) {
    const row = byId.get(cur);
    if (!row) break;
    result.add(cur);
    cur = row.ppid;
  }

  // ollama server processes
  for (const row of rows) {
    const base = normalizeImageName(row.name);
    if (base === 'ollama' || base === 'ollama app') result.add(row.pid);
  }
  return [...result];
}

function listProcesses(): Promise<ProcRow[]> {
  if (process.platform === 'win32') return listProcessesWindows();
  return listProcessesPosix();
}

function powershellExecutable(): string {
  const root = process.env.SystemRoot ?? process.env.windir;
  if (root) return path.win32.join(root, 'System32', 'WindowsPowerShell', 'v1.0', 'powershell.exe');
  return 'powershell.exe';
}

function listProcessesWindows(): Promise<ProcRow[]> {
  const script =
    "Get-CimInstance Win32_Process | ForEach-Object { '{0}|{1}|{2}' -f $_.ProcessId, $_.ParentProcessId, $_.Name }";
  return spawnCapture(powershellExecutable(), [
    '-NoLogo',
    '-NoProfile',
    '-NonInteractive',
    '-ExecutionPolicy',
    'Bypass',
    '-Command',
    script,
  ]).then((out) => parseRows(out, '|'));
}

function listProcessesPosix(): Promise<ProcRow[]> {
  return spawnCapture('ps', ['-A', '-o', 'pid=,ppid=,comm=']).then((out) => parsePosixRows(out));
}

function parseRows(output: string, sep: string): ProcRow[] {
  const rows: ProcRow[] = [];
  for (const line of output.split(/\r?\n/)) {
    const parts = line.split(sep);
    if (parts.length < 3) continue;
    const pid = Number(parts[0].trim());
    const ppid = Number(parts[1].trim());
    const name = parts.slice(2).join(sep).trim();
    if (Number.isInteger(pid) && pid > 0) rows.push({ pid, ppid: Number.isInteger(ppid) ? ppid : 0, name });
  }
  return rows;
}

function parsePosixRows(output: string): ProcRow[] {
  const rows: ProcRow[] = [];
  for (const line of output.split(/\r?\n/)) {
    const m = /^\s*(\d+)\s+(\d+)\s+(.*\S)?\s*$/.exec(line);
    if (!m) continue;
    rows.push({ pid: Number(m[1]), ppid: Number(m[2]), name: (m[3] ?? '').trim() });
  }
  return rows;
}

function spawnCapture(file: string, args: string[]): Promise<string> {
  return new Promise<string>((resolve, reject) => {
    let child;
    try {
      child = spawn(file, args, { stdio: ['ignore', 'pipe', 'ignore'], windowsHide: true });
    } catch (err) {
      reject(err);
      return;
    }
    let out = '';
    let settled = false;
    const timer = setTimeout(() => {
      if (settled) return;
      settled = true;
      try {
        child.kill();
      } catch {
        /* ignore */
      }
      reject(new Error('process listing timed out'));
    }, PID_QUERY_TIMEOUT_MS);
    timer.unref?.();
    child.stdout?.setEncoding('utf8');
    child.stdout?.on('data', (chunk: string) => {
      if (out.length < 4_000_000) out += chunk;
    });
    child.on('error', (err) => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      reject(err);
    });
    child.on('close', () => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      resolve(out);
    });
  });
}
