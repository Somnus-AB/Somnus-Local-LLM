import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import { detectApps, loadDetectedApps, sortVersionsDesc, type DetectedApps } from '../../src/server/skills/detect';
import {
  MAX_SKILL_BODY_BYTES,
  MAX_SKILLS_BLOCK_BYTES,
  fillAppPlaceholders,
  getSkill,
  installStarterSkills,
  loadSkills,
  matchSkills,
  parseFrontmatter,
  parseSkillFile,
  scoreSkill,
  skillsBlock,
  skillsIndex,
  taskTextOf,
} from '../../src/server/skills/index';
import { useSkillTool } from '../../src/server/tools/skills';
import { configureSkills } from '../../src/server/skills/index';
import type { ToolContext } from '../../src/server/tools/types';

let tmp: string;
let dataDir: string;
let workspace: string;

const apps: DetectedApps = {
  detectedAt: Date.now(),
  platform: 'win32',
  apps: {
    unity_editor: { path: 'C:\\Unity\\Editor\\Unity.exe', version: '6000.1.0f1' },
    houdini_hython: { path: null, note: 'only Houdini Engine found' },
    docker: { path: 'C:\\docker.exe' },
  },
};

function writeSkill(root: string, name: string, meta: Record<string, string>, body: string): string {
  const dir = path.join(root, name);
  fs.mkdirSync(dir, { recursive: true });
  const fm = Object.entries(meta)
    .map(([k, v]) => `${k}: ${v}`)
    .join('\n');
  const file = path.join(dir, 'SKILL.md');
  fs.writeFileSync(file, `---\n${fm}\n---\n${body}`);
  return file;
}

beforeAll(() => {
  tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'lc-skills-'));
  dataDir = path.join(tmp, 'data');
  workspace = path.join(tmp, 'ws');
  fs.mkdirSync(dataDir, { recursive: true });
  fs.mkdirSync(workspace, { recursive: true });
  const g = path.join(dataDir, 'skills');
  writeSkill(g, 'unity', { name: 'unity', description: 'Unity from the command line', triggers: '[unity, editmode, playmode tests]', apps: '[unity_editor]', version: '2', starter: 'true', verified: '2026-10-30' }, '## Open\n`{{apps.unity_editor}}` -projectPath X\n\n## Verify\nexit 0');
  writeSkill(g, 'houdini', { name: 'houdini', description: 'Houdini headless', triggers: '[houdini, hython, .hip]', apps: '[houdini_hython]' }, 'run `{{apps.houdini_hython}} script.py`');
  writeSkill(g, 'docker', { name: 'docker', description: 'Containers', triggers: '[docker, container]', apps: '[docker]' }, 'docker build');
  writeSkill(g, '_ignored', { name: 'hidden' }, 'not a skill');
  // a project skill that overrides the global docker one
  writeSkill(path.join(workspace, '.localclaude', 'skills'), 'docker', { name: 'docker', description: 'Project docker', triggers: '[docker]', apps: '[]' }, 'docker compose up -d');
});

afterAll(() => {
  fs.rmSync(tmp, { recursive: true, force: true });
});

describe('skills: parsing', () => {
  it('parses frontmatter and body, tolerating CRLF and a BOM', () => {
    const r = parseFrontmatter('\uFEFF---\r\nname: x\r\ndescription: hello there\r\n---\r\nbody line\r\n');
    expect(r.meta).toEqual({ name: 'x', description: 'hello there' });
    expect(r.body).toBe('body line\n');
    expect(parseFrontmatter('no frontmatter').meta).toEqual({});
  });

  it('fills app placeholders and marks missing apps', () => {
    expect(fillAppPlaceholders('run {{apps.unity_editor}} and {{ apps.docker }}', apps)).toBe('run C:\\Unity\\Editor\\Unity.exe and C:\\docker.exe');
    expect(fillAppPlaceholders('{{apps.houdini_hython}}', apps)).toContain('not found on this machine');
    expect(fillAppPlaceholders('{{apps.nothing}}', null)).toContain('not found on this machine');
  });

  it('builds a Skill with availability from the apps list', () => {
    const s = parseSkillFile('---\nname: Houdini Stuff\ntriggers: hython, hip\napps: houdini_hython\n---\nbody', 'f', 'global', apps)!;
    expect(s.name).toBe('houdini-stuff');
    expect(s.triggers).toEqual(['hython', 'hip']);
    expect(s.available).toBe(false);
    expect(s.missingApps).toEqual(['houdini_hython']);
    expect(s.version).toBe(1);
    expect(s.verified).toBeNull();
  });
});

describe('skills: loading and matching', () => {
  it('loads global + project skills, project wins on a name clash, ignores _folders', () => {
    const skills = loadSkills({ dataDir, workspace, apps });
    expect(skills.map((s) => s.name)).toEqual(['docker', 'houdini', 'unity']);
    const docker = getSkill(skills, 'docker')!;
    expect(docker.scope).toBe('project');
    expect(docker.body).toContain('compose');
    expect(getSkill(skills, 'Unity')?.verified).toBe('2026-10-30');
    expect(getSkill(skills, 'unity')?.body).toContain('C:\\Unity\\Editor\\Unity.exe');
  });

  it('matches skills by trigger phrases in the task text, best first, at most 3', () => {
    const skills = loadSkills({ dataDir, workspace, apps });
    const m = matchSkills(skills, 'Please run the PlayMode tests in my Unity project and then build a docker container for it');
    expect(m.map((s) => s.name)).toEqual(['unity', 'docker']);
    expect(matchSkills(skills, 'nothing relevant here')).toEqual([]);
    expect(matchSkills(skills, 'the unityengine namespace alone is not the trigger word')).toEqual([]);
    expect(scoreSkill(getSkill(skills, 'houdini')!, 'open the .hip in hython')).toBeGreaterThan(1);
  });

  it('taskTextOf takes the latest user messages only', () => {
    const t = taskTextOf([
      { role: 'user', content: 'first' },
      { role: 'assistant', content: 'ignored' },
      { role: 'user', content: 'second' },
      { role: 'user', content: 'third' },
    ]);
    expect(t).toBe('second\nthird');
  });
});

describe('skills: the prompt block', () => {
  it('always lists every skill and includes matched bodies with availability notes', () => {
    const skills = loadSkills({ dataDir, workspace, apps });
    const block = skillsBlock(skills, matchSkills(skills, 'render the .hip with hython'))!;
    expect(block.startsWith('# Skills')).toBe(true);
    expect(block).toContain('- unity — Unity from the command line');
    expect(block).toContain('- houdini — Houdini headless (NOT available: needs houdini_hython)');
    expect(block).toContain('## Skill: houdini — NOT AVAILABLE on this machine');
    expect(block).not.toContain('## Skill: unity');
    expect(skillsBlock([], [])).toBeNull();
  });

  it('caps each body and the whole block', () => {
    const big = parseSkillFile(`---\nname: big\ntriggers: big\n---\n${'x'.repeat(MAX_SKILL_BODY_BYTES * 2)}`, 'f', 'global', null)!;
    const skills = [big, ...Array.from({ length: 5 }, (_, i) => parseSkillFile(`---\nname: b${i}\ntriggers: b${i}\n---\n${'y'.repeat(MAX_SKILL_BODY_BYTES - 100)}`, 'f', 'global', null)!)];
    const block = skillsBlock(skills, skills)!;
    expect(Buffer.byteLength(block, 'utf8')).toBeLessThanOrEqual(MAX_SKILLS_BLOCK_BYTES + 200);
    expect(block).toContain('…(truncated)');
    expect(skillsIndex(skills, 60).split('\n').length).toBeLessThan(skills.length + 1);
  });
});

describe('skills: starter install and detection', () => {
  it('installs shipped skills when missing and updates starter copies only when the shipped version is newer', () => {
    const src = path.join(tmp, 'shipped');
    writeSkill(src, 'unity', { name: 'unity', description: 'v3', version: '3', starter: 'true' }, 'new body');
    writeSkill(src, 'fresh', { name: 'fresh', description: 'new one', version: '1', starter: 'true' }, 'hello');
    const first = installStarterSkills(dataDir, src);
    expect(first.sort()).toEqual(['fresh', 'unity']);
    expect(fs.readFileSync(path.join(dataDir, 'skills', 'unity', 'SKILL.md'), 'utf8')).toContain('new body');
    // the user edits their copy and drops the starter flag → never overwritten again
    fs.writeFileSync(path.join(dataDir, 'skills', 'unity', 'SKILL.md'), '---\nname: unity\nversion: 1\n---\nmine');
    writeSkill(src, 'unity', { name: 'unity', description: 'v4', version: '4', starter: 'true' }, 'newer');
    expect(installStarterSkills(dataDir, src)).toEqual([]);
    expect(fs.readFileSync(path.join(dataDir, 'skills', 'unity', 'SKILL.md'), 'utf8')).toContain('mine');
    expect(installStarterSkills(dataDir, null)).toEqual([]);
  });

  it('the shipped starter skills parse and name their apps', () => {
    const shipped = path.resolve(__dirname, '..', '..', 'resources', 'skills');
    const skills = loadSkills({ dataDir: null, workspace: null, apps }).concat();
    expect(skills).toEqual([]);
    const all = fs.readdirSync(shipped);
    expect(all).toContain('unity');
    expect(all).toContain('houdini');
    for (const name of all) {
      const s = parseSkillFile(fs.readFileSync(path.join(shipped, name, 'SKILL.md'), 'utf8'), name, 'global', apps)!;
      expect(s.name, name).toBe(name);
      expect(s.description.length, name).toBeGreaterThan(10);
      expect(s.triggers.length, name).toBeGreaterThan(0);
      expect(s.starter, name).toBe(true);
      expect(s.body, name).toContain('## Verify');
      expect(s.body, name).not.toMatch(/\{\{\s*apps\./);
    }
  });

  it('sorts version folders newest first and detects by file-system checks only', () => {
    expect(sortVersionsDesc(['2022.3.5f1', '6000.1.0f1', '2021.3.40f1'])).toEqual(['6000.1.0f1', '2022.3.5f1', '2021.3.40f1']);
    expect(sortVersionsDesc(['UE_5.7', 'UE_5.8'])).toEqual(['UE_5.8', 'UE_5.7']);
    const pf = path.join(tmp, 'pf');
    fs.mkdirSync(path.join(pf, 'Unity', 'Hub', 'Editor', '6000.1.0f1', 'Editor'), { recursive: true });
    fs.writeFileSync(path.join(pf, 'Unity', 'Hub', 'Editor', '6000.1.0f1', 'Editor', 'Unity.exe'), '');
    fs.mkdirSync(path.join(pf, 'Side Effects Software', 'Houdini Engine'), { recursive: true });
    const d = detectApps({ env: { PATH: '' }, programFiles: pf, programFilesX86: pf, localAppData: path.join(tmp, 'local'), home: tmp, platform: 'win32', now: 5 });
    expect(d.apps.unity_editor.path).toBe(path.join(pf, 'Unity', 'Hub', 'Editor', '6000.1.0f1', 'Editor', 'Unity.exe'));
    expect(d.apps.unity_editor.version).toBe('6000.1.0f1');
    expect(d.apps.houdini_hython.path).toBeNull();
    expect(d.apps.houdini_hython.note).toContain('Houdini Engine');
    expect(d.apps.node.path).toBeNull();
    expect(d.detectedAt).toBe(5);
  });

  it('caches detection in the data dir and refreshes when stale or forced', () => {
    let calls = 0;
    const detect = () => {
      calls++;
      return { detectedAt: Date.now(), platform: 'win32', apps: { git: { path: `g${calls}` } } };
    };
    const a = loadDetectedApps(dataDir, { detect })!;
    const b = loadDetectedApps(dataDir, { detect })!;
    expect(calls).toBe(1);
    expect(b.apps.git.path).toBe(a.apps.git.path);
    const c = loadDetectedApps(dataDir, { detect, force: true })!;
    expect(calls).toBe(2);
    expect(c.apps.git.path).toBe('g2');
    expect(fs.existsSync(path.join(dataDir, 'skills', '_detected.json'))).toBe(true);
  });
});

describe('use_skill tool', () => {
  const ctx = { sessionId: 's', workspace: '', signal: new AbortController().signal, onOutput() {}, async askUser() { return ''; }, setTodos() {}, maxOutputChars: 100000 } as unknown as ToolContext;

  it('returns a skill body with availability and verification notes, and lists names when unknown', async () => {
    configureSkills({ dataDir });
    fs.writeFileSync(path.join(dataDir, 'skills', '_detected.json'), JSON.stringify(apps));
    const r = await useSkillTool.execute({ name: 'Unity' }, { ...ctx, workspace });
    expect(r.isError).toBeFalsy();
    expect(r.content).toContain('# Skill: unity');
    expect(r.content).toContain('Not yet verified');
    const h = await useSkillTool.execute({ name: 'houdini' }, { ...ctx, workspace });
    expect(h.content).toContain('NOT AVAILABLE on this machine (missing: houdini_hython)');
    const missing = await useSkillTool.execute({ name: 'nope' }, { ...ctx, workspace });
    expect(missing.isError).toBe(true);
    expect(missing.content).toContain('Available skills: docker, fresh, houdini, unity');
    expect(useSkillTool.permission).toBe('read');
    expect(useSkillTool.allowedInPlanMode).toBe(true);
  });
});
