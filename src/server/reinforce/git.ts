import { execFile } from 'node:child_process';
import fs from 'node:fs';
import fsp from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';

/**
 * Git helper for Reinforce checkpoints (SPEC-PHASE3.md §4.2). Every operation runs `git` via execFile (no shell) in
 * the workspace. Rules: never touches the user's global/system git config (identity is written with `--local` only
 * when it is unset everywhere), never pushes, never force-pushes, and history-rewriting operations (`reset --hard`)
 * are only called by the engine on the run branch.
 */

export class GitError extends Error {
  constructor(
    message: string,
    readonly args: readonly string[],
    readonly exitCode: number | null,
    readonly stderr: string,
  ) {
    super(message);
    this.name = 'GitError';
  }
}

export interface GitResult {
  code: number;
  stdout: string;
  stderr: string;
}

export interface GitRunOptions {
  /** Resolve with the result instead of throwing on a non-zero exit code */
  allowFail?: boolean;
  timeoutMs?: number;
}

export interface GitHelperOptions {
  /** Extra environment variables (tests isolate config with GIT_CONFIG_GLOBAL / GIT_CONFIG_NOSYSTEM) */
  env?: NodeJS.ProcessEnv;
  /** git executable (default "git" from PATH) */
  binary?: string;
}

export const GITIGNORE_ENTRIES = ['node_modules', 'dist', 'build', '.venv', '__pycache__', '.env'] as const;
export const REINFORCE_IDENTITY = { name: 'Somnus', email: 'somnus@localhost' } as const;

const DEFAULT_TIMEOUT_MS = 120_000;
const MAX_BUFFER = 64 * 1024 * 1024;

function describeArgs(args: readonly string[]): string {
  const shown = args.map((a) => (/\s/.test(a) ? JSON.stringify(a) : a)).join(' ');
  return shown.length > 160 ? `${shown.slice(0, 159)}…` : shown;
}

function lastLines(text: string, count = 6): string {
  return text.trim().split(/\r?\n/).slice(-count).join('\n');
}

/** `C:/Users/x` (git on Windows) → `C:\Users\x`. */
function normalizeGitPath(p: string): string {
  return path.normalize(p.trim());
}

export class Git {
  private readonly env: NodeJS.ProcessEnv;
  private readonly binary: string;

  constructor(opts: GitHelperOptions = {}) {
    this.binary = opts.binary ?? 'git';
    this.env = {
      ...process.env,
      ...opts.env,
      GIT_TERMINAL_PROMPT: '0',
      GIT_PAGER: 'cat',
      GIT_OPTIONAL_LOCKS: '0',
      GCM_INTERACTIVE: 'never',
    };
  }

  /** Runs `git <args>` in `cwd`. Throws GitError with the stderr tail on failure (unless allowFail). */
  run(cwd: string, args: readonly string[], opts: GitRunOptions = {}): Promise<GitResult> {
    const fullArgs = ['-c', 'core.quotepath=false', ...args];
    return new Promise<GitResult>((resolve, reject) => {
      execFile(
        this.binary,
        fullArgs,
        {
          cwd,
          env: this.env,
          windowsHide: true,
          maxBuffer: MAX_BUFFER,
          timeout: opts.timeoutMs ?? DEFAULT_TIMEOUT_MS,
          encoding: 'utf8',
        },
        (err, stdout, stderr) => {
          const out = typeof stdout === 'string' ? stdout : '';
          const errText = typeof stderr === 'string' ? stderr : '';
          if (!err) {
            resolve({ code: 0, stdout: out, stderr: errText });
            return;
          }
          const e = err as NodeJS.ErrnoException & { code?: string | number; killed?: boolean; signal?: string };
          if (e.code === 'ENOENT') {
            reject(
              new GitError(
                'Git is not installed or not on PATH. Reinforce needs Git for its checkpoints — install Git for Windows (https://git-scm.com) and restart Somnus AI DevTool.',
                args,
                null,
                '',
              ),
            );
            return;
          }
          if (e.killed || (e.signal && typeof e.code !== 'number')) {
            reject(new GitError(`git ${describeArgs(args)} timed out.`, args, null, errText));
            return;
          }
          const code = typeof e.code === 'number' ? e.code : 1;
          if (opts.allowFail) {
            resolve({ code, stdout: out, stderr: errText });
            return;
          }
          const detail = lastLines(errText) || lastLines(out) || e.message;
          reject(new GitError(`git ${describeArgs(args)} failed: ${detail}`, args, code, errText));
        },
      );
    });
  }

  async version(): Promise<string> {
    const r = await this.run(os.tmpdir(), ['--version']);
    return r.stdout.trim();
  }

  /** Repository root containing `cwd`, or null when `cwd` is not inside a work tree. */
  async topLevel(cwd: string): Promise<string | null> {
    const r = await this.run(cwd, ['rev-parse', '--show-toplevel'], { allowFail: true });
    if (r.code !== 0) return null;
    const top = r.stdout.trim();
    return top ? normalizeGitPath(top) : null;
  }

  async init(cwd: string): Promise<void> {
    await this.run(cwd, ['init', '-q']);
  }

  async hasCommits(cwd: string): Promise<boolean> {
    const r = await this.run(cwd, ['rev-parse', '--verify', '-q', 'HEAD^{commit}'], { allowFail: true });
    return r.code === 0 && r.stdout.trim() !== '';
  }

  async headSha(cwd: string): Promise<string> {
    const r = await this.run(cwd, ['rev-parse', 'HEAD']);
    return r.stdout.trim();
  }

  async commitExists(cwd: string, sha: string): Promise<boolean> {
    if (!/^[0-9a-f]{4,64}$/i.test(sha)) return false;
    const r = await this.run(cwd, ['cat-file', '-e', `${sha}^{commit}`], { allowFail: true });
    return r.code === 0;
  }

  /** True when there are staged, unstaged or untracked (not ignored) changes. */
  async isDirty(cwd: string): Promise<boolean> {
    const r = await this.run(cwd, ['status', '--porcelain']);
    return r.stdout.trim() !== '';
  }

  /** Effective config value (local › global › system), null when unset. */
  async configGet(cwd: string, key: string): Promise<string | null> {
    const r = await this.run(cwd, ['config', '--get', key], { allowFail: true });
    if (r.code !== 0) return null;
    const v = r.stdout.trim();
    return v ? v : null;
  }

  /** Sets repo-local user.name / user.email only when they are not configured anywhere. Returns the keys it set. */
  async ensureIdentity(cwd: string): Promise<string[]> {
    const set: string[] = [];
    if (!(await this.configGet(cwd, 'user.name'))) {
      await this.run(cwd, ['config', '--local', 'user.name', REINFORCE_IDENTITY.name]);
      set.push('user.name');
    }
    if (!(await this.configGet(cwd, 'user.email'))) {
      await this.run(cwd, ['config', '--local', 'user.email', REINFORCE_IDENTITY.email]);
      set.push('user.email');
    }
    return set;
  }

  /** Appends `pattern` to the repository's info/exclude file (not versioned) if it is not listed yet. */
  async ensureExcluded(cwd: string, pattern: string): Promise<boolean> {
    const r = await this.run(cwd, ['rev-parse', '--git-path', 'info/exclude']);
    const rel = r.stdout.trim();
    const file = path.isAbsolute(rel) ? normalizeGitPath(rel) : path.resolve(cwd, rel);
    let current = '';
    try {
      current = await fsp.readFile(file, 'utf8');
    } catch (err) {
      if ((err as NodeJS.ErrnoException).code !== 'ENOENT') throw err;
    }
    const lines = current.split(/\r?\n/).map((l) => l.trim());
    const bare = pattern.replace(/\/+$/, '');
    if (lines.includes(pattern) || lines.includes(bare) || lines.includes(`/${pattern}`) || lines.includes(`/${bare}`)) {
      return false;
    }
    await fsp.mkdir(path.dirname(file), { recursive: true });
    const prefix = current && !current.endsWith('\n') ? '\n' : '';
    await fsp.appendFile(file, `${prefix}${pattern}\n`, 'utf8');
    return true;
  }

  /** Writes a .gitignore with common build/dependency folders when the workspace has none. */
  async ensureGitignore(cwd: string): Promise<boolean> {
    const file = path.join(cwd, '.gitignore');
    if (fs.existsSync(file)) return false;
    await fsp.writeFile(file, `${GITIGNORE_ENTRIES.join('\n')}\n`, 'utf8');
    return true;
  }

  /**
   * Stages everything (`git add -A`) and commits. Returns the HEAD sha and whether a commit was created. Without
   * changes nothing is committed unless `allowEmpty`. Checkpoint commits skip hooks and signing prompts: they are
   * automatic local snapshots and must never block on a pre-commit hook or a GPG passphrase dialog.
   */
  async commitAll(cwd: string, message: string, opts: { allowEmpty?: boolean } = {}): Promise<{ sha: string; created: boolean }> {
    await this.run(cwd, ['add', '-A']);
    const hasHead = await this.hasCommits(cwd);
    let changed = true;
    if (hasHead) {
      const diff = await this.run(cwd, ['diff', '--cached', '--quiet'], { allowFail: true });
      changed = diff.code !== 0;
    }
    if (!changed && !opts.allowEmpty) return { sha: await this.headSha(cwd), created: false };
    const args = ['-c', 'commit.gpgsign=false', 'commit', '-q', '--no-verify', '-m', message];
    if (!changed || !hasHead) args.push('--allow-empty');
    await this.run(cwd, args);
    return { sha: await this.headSha(cwd), created: true };
  }

  /** Short branch name, or null for a detached HEAD. */
  async currentBranch(cwd: string): Promise<string | null> {
    const r = await this.run(cwd, ['symbolic-ref', '--short', '-q', 'HEAD'], { allowFail: true });
    if (r.code !== 0) return null;
    const name = r.stdout.trim();
    return name || null;
  }

  async branchExists(cwd: string, name: string): Promise<boolean> {
    const r = await this.run(cwd, ['rev-parse', '--verify', '-q', `refs/heads/${name}`], { allowFail: true });
    return r.code === 0;
  }

  /** Switches to `name`, creating it from HEAD when it does not exist. */
  async switchBranch(cwd: string, name: string): Promise<{ created: boolean }> {
    if (await this.branchExists(cwd, name)) {
      await this.run(cwd, ['checkout', '-q', name]);
      return { created: false };
    }
    await this.run(cwd, ['checkout', '-q', '-b', name]);
    return { created: true };
  }

  /** Creates or moves a local tag (never pushed). */
  async tag(cwd: string, name: string, sha: string): Promise<void> {
    await this.run(cwd, ['tag', '-f', name, sha]);
  }

  async resetHard(cwd: string, sha: string): Promise<void> {
    await this.run(cwd, ['reset', '-q', '--hard', sha]);
  }

  /** Untracked, not ignored files (workspace-relative, forward slashes). */
  async untrackedFiles(cwd: string): Promise<string[]> {
    const r = await this.run(cwd, ['ls-files', '--others', '--exclude-standard', '-z']);
    return r.stdout.split('\0').filter(Boolean);
  }

  /** `git diff --stat <from>` of the working tree plus a list of new (untracked) files. */
  async diffStat(cwd: string, from: string): Promise<string> {
    const stat = await this.run(cwd, ['diff', '--stat=120', from], { allowFail: true });
    const untracked = await this.untrackedFiles(cwd);
    const parts: string[] = [];
    const statText = stat.code === 0 ? stat.stdout.trim() : '';
    parts.push(statText || '(no changes to tracked files)');
    if (untracked.length) {
      const shown = untracked.slice(0, 100);
      parts.push(
        `New files (not committed yet):\n${shown.map((f) => ` ${f}`).join('\n')}${
          untracked.length > shown.length ? `\n … ${untracked.length - shown.length} more` : ''
        }`,
      );
    }
    return parts.join('\n\n');
  }

  /** Files changed since `from` (tracked changes + untracked files), workspace-relative. */
  async changedFiles(cwd: string, from: string): Promise<string[]> {
    const r = await this.run(cwd, ['diff', '--name-only', '-z', from], { allowFail: true });
    const tracked = r.code === 0 ? r.stdout.split('\0').filter(Boolean) : [];
    const untracked = await this.untrackedFiles(cwd);
    return [...new Set([...tracked, ...untracked])];
  }

  /** Tracked + untracked (not ignored) files, workspace-relative. */
  async listFiles(cwd: string): Promise<string[]> {
    const r = await this.run(cwd, ['ls-files', '--cached', '--others', '--exclude-standard', '-z']);
    return [...new Set(r.stdout.split('\0').filter(Boolean))];
  }
}

/** Renders a file list as an indented tree limited to `depth` levels (deeper content is summarized per folder). */
export function renderFileTree(files: readonly string[], depth = 3, maxLines = 250): string {
  interface Node {
    dirs: Map<string, Node>;
    files: string[];
    count: number;
  }
  const root: Node = { dirs: new Map(), files: [], count: 0 };
  for (const raw of files) {
    const parts = raw.replace(/\\/g, '/').split('/').filter(Boolean);
    if (!parts.length) continue;
    let node = root;
    node.count++;
    for (let i = 0; i < parts.length - 1; i++) {
      let child = node.dirs.get(parts[i]);
      if (!child) {
        child = { dirs: new Map(), files: [], count: 0 };
        node.dirs.set(parts[i], child);
      }
      child.count++;
      node = child;
    }
    node.files.push(parts[parts.length - 1]);
  }
  const lines: string[] = [];
  let truncated = false;
  const walk = (node: Node, level: number, indent: string) => {
    const dirNames = [...node.dirs.keys()].sort((a, b) => a.localeCompare(b));
    for (const name of dirNames) {
      if (lines.length >= maxLines) {
        truncated = true;
        return;
      }
      const child = node.dirs.get(name)!;
      if (level + 1 >= depth) {
        lines.push(`${indent}${name}/ (${child.count} file${child.count === 1 ? '' : 's'})`);
      } else {
        lines.push(`${indent}${name}/`);
        walk(child, level + 1, `${indent}  `);
      }
    }
    for (const f of [...node.files].sort((a, b) => a.localeCompare(b))) {
      if (lines.length >= maxLines) {
        truncated = true;
        return;
      }
      lines.push(`${indent}${f}`);
    }
  };
  walk(root, 0, '');
  if (!lines.length) return '(no files)';
  if (truncated) lines.push(`… (${files.length} files in total)`);
  return lines.join('\n');
}
