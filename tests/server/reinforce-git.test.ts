import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { afterEach, beforeEach, describe, expect, it } from 'vitest';
import { GITIGNORE_ENTRIES, Git, GitError, REINFORCE_IDENTITY, renderFileTree } from '../../src/server/reinforce/git';

let tmp: string;
let ws: string;
let git: Git;

beforeEach(() => {
  tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'lc-rf-git-'));
  ws = path.join(tmp, 'ws');
  fs.mkdirSync(ws);
  const globalConfig = path.join(tmp, 'gitconfig');
  fs.writeFileSync(globalConfig, '');
  git = new Git({ env: { GIT_CONFIG_GLOBAL: globalConfig, GIT_CONFIG_NOSYSTEM: '1', GIT_CEILING_DIRECTORIES: tmp } });
});

afterEach(() => {
  fs.rmSync(tmp, { recursive: true, force: true, maxRetries: 10, retryDelay: 50 });
});

describe('reinforce git helper', () => {
  it('initializes a repository with identity, .gitignore and exclude entries (idempotent)', async () => {
    expect(await git.topLevel(ws)).toBeNull();
    await git.init(ws);
    expect(path.normalize((await git.topLevel(ws))!).toLowerCase()).toBe(path.normalize(fs.realpathSync.native(ws)).toLowerCase());
    expect(await git.hasCommits(ws)).toBe(false);

    expect(await git.ensureGitignore(ws)).toBe(true);
    expect(await git.ensureGitignore(ws)).toBe(false);
    const ignore = fs.readFileSync(path.join(ws, '.gitignore'), 'utf8');
    for (const entry of GITIGNORE_ENTRIES) expect(ignore).toContain(entry);

    expect(await git.ensureIdentity(ws)).toEqual(['user.name', 'user.email']);
    expect(await git.ensureIdentity(ws)).toEqual([]);
    expect(await git.configGet(ws, 'user.name')).toBe(REINFORCE_IDENTITY.name);

    expect(await git.ensureExcluded(ws, '.localclaude/')).toBe(true);
    expect(await git.ensureExcluded(ws, '.localclaude/')).toBe(false);
    fs.mkdirSync(path.join(ws, '.localclaude'));
    fs.writeFileSync(path.join(ws, '.localclaude', 'LEARNINGS.md'), '- lesson\n');
    expect(await git.untrackedFiles(ws)).toEqual(['.gitignore']);
  });

  it('commits, detects changes, branches, tags and resets', async () => {
    await git.init(ws);
    await git.ensureIdentity(ws);
    const first = await git.commitAll(ws, 'reinforce: baseline', { allowEmpty: true });
    expect(first.created).toBe(true);
    expect(await git.hasCommits(ws)).toBe(true);
    expect(await git.isDirty(ws)).toBe(false);
    expect(await git.commitAll(ws, 'nothing')).toEqual({ sha: first.sha, created: false });

    expect(await git.switchBranch(ws, 'reinforce/abcd1234')).toEqual({ created: true });
    expect(await git.currentBranch(ws)).toBe('reinforce/abcd1234');

    fs.writeFileSync(path.join(ws, 'app.txt'), 'v1\n');
    expect(await git.isDirty(ws)).toBe(true);
    expect(await git.changedFiles(ws, first.sha)).toEqual(['app.txt']);
    expect(await git.diffStat(ws, first.sha)).toContain('app.txt');
    const v1 = await git.commitAll(ws, 'reinforce: #1 score 40');
    expect(v1.created).toBe(true);

    fs.writeFileSync(path.join(ws, 'app.txt'), 'v2\n');
    fs.writeFileSync(path.join(ws, 'extra.txt'), 'x\n');
    const v2 = await git.commitAll(ws, 'reinforce: #2 attempt');
    await git.tag(ws, 'reinforce/abcd1234/iter-2', v2.sha);
    expect(await git.commitExists(ws, v2.sha)).toBe(true);
    expect(await git.commitExists(ws, 'not-a-sha')).toBe(false);

    await git.resetHard(ws, v1.sha);
    expect(fs.readFileSync(path.join(ws, 'app.txt'), 'utf8')).toBe('v1\n');
    expect(fs.existsSync(path.join(ws, 'extra.txt'))).toBe(false);
    expect(await git.headSha(ws)).toBe(v1.sha);
    const tags = await git.run(ws, ['tag', '--list']);
    expect(tags.stdout).toContain('reinforce/abcd1234/iter-2');

    expect(await git.switchBranch(ws, 'reinforce/abcd1234')).toEqual({ created: false });
    expect((await git.listFiles(ws)).sort()).toEqual(['app.txt']);
  });

  it('reports failures as GitError with the stderr tail', async () => {
    await git.init(ws);
    await expect(git.run(ws, ['checkout', 'no-such-branch'])).rejects.toBeInstanceOf(GitError);
    const r = await git.run(ws, ['checkout', 'no-such-branch'], { allowFail: true });
    expect(r.code).not.toBe(0);
    const missing = new Git({ binary: path.join(tmp, 'no-git-here.exe') });
    await expect(missing.version()).rejects.toThrow(/Git is not installed/);
  });

  it('renders a depth-limited file tree', () => {
    const tree = renderFileTree(['src/a.ts', 'src/deep/x/y.ts', 'README.md', 'src/deep/z.ts'], 2);
    expect(tree).toContain('src/');
    expect(tree).toContain('  deep/ (2 files)');
    expect(tree).toContain('  a.ts');
    expect(tree).toContain('README.md');
    expect(renderFileTree([])).toBe('(no files)');
  });
});
