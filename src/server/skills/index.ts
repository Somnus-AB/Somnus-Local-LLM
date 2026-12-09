import fs from 'node:fs';
import path from 'node:path';
import { resourcesDir } from '../appPaths';
import type { DetectedApps } from './detect';

/**
 * Skills library (SPEC-PHASE3 §23.1): procedures the Code agent loads when a task matches.
 * A skill is `<name>/SKILL.md` with a small frontmatter (name, description, triggers, apps, verified, version,
 * starter) and a body: the procedure in plain words with the exact commands and paths for this machine
 * (`{{apps.<key>}}` placeholders are filled from the detected apps) and the checks that prove each step worked.
 * Global skills live in `<dataDir>/skills/`, project skills in `<workspace>/.localclaude/skills/` (project wins on
 * a name clash). The starter skills ship in `resources/skills/` and are installed on start.
 */

export interface Skill {
  name: string;
  description: string;
  /** Keywords / phrases; the skill is injected when the task text contains one of them (or the name) */
  triggers: string[];
  /** Detected-app keys the skill needs (detect.ts); missing ones make the skill "not available on this machine" */
  apps: string[];
  /** ISO date the procedure last worked on this machine, or null */
  verified: string | null;
  version: number;
  /** Shipped with the app (updated on upgrade unless the user removed the flag) */
  starter: boolean;
  /** Markdown body with placeholders already filled */
  body: string;
  file: string;
  scope: 'global' | 'project';
  available: boolean;
  missingApps: string[];
}

export interface SkillsConfig {
  dataDir: string | null;
}

/** Caps for the prompt block (SPEC §23.1) */
export const MAX_SKILL_INDEX_BYTES = 2 * 1024;
export const MAX_SKILL_BODY_BYTES = 8 * 1024;
export const MAX_SKILLS_BLOCK_BYTES = 20 * 1024;
export const MAX_MATCHED_SKILLS = 3;
const MAX_SKILL_FILE_BYTES = 64 * 1024;

const SKILL_FILE = 'SKILL.md';
const NOT_FOUND = '(not found on this machine — install it, then run app detection again)';

let config: SkillsConfig = { dataDir: null };

/** Set once at service start (the use_skill tool has no other way to learn the data dir). */
export function configureSkills(next: Partial<SkillsConfig>): void {
  config = { ...config, ...next };
}

export function skillsConfig(): SkillsConfig {
  return config;
}

export function globalSkillsDir(dataDir: string): string {
  return path.join(dataDir, 'skills');
}

export function projectSkillsDir(workspace: string): string {
  return path.join(workspace, '.localclaude', 'skills');
}

const byteLength = (s: string) => Buffer.byteLength(s, 'utf8');

function fitBytes(text: string, max: number): string {
  if (byteLength(text) <= max) return text;
  let cut = text;
  while (byteLength(cut) > max - 24 && cut.length > 0) cut = cut.slice(0, Math.floor(cut.length * 0.9));
  return `${cut.trimEnd()}\n…(truncated)`;
}

// ───────── frontmatter ─────────

function parseList(raw: string): string[] {
  const t = raw.trim();
  const inner = t.startsWith('[') && t.endsWith(']') ? t.slice(1, -1) : t;
  return inner
    .split(',')
    .map((s) => s.trim().replace(/^["']|["']$/g, ''))
    .filter(Boolean);
}

export interface ParsedSkillFile {
  meta: Record<string, string>;
  body: string;
}

/** Splits `---\nkey: value\n---\nbody`. Values are plain strings; lists are `[a, b]` or `a, b`. */
export function parseFrontmatter(text: string): ParsedSkillFile {
  const src = text.replace(/^﻿/, '').replace(/\r\n/g, '\n');
  const m = src.match(/^---\n([\s\S]*?)\n---\n?/);
  if (!m) return { meta: {}, body: src };
  const meta: Record<string, string> = {};
  for (const line of m[1].split('\n')) {
    const kv = line.match(/^([A-Za-z_][\w-]*)\s*:\s*(.*)$/);
    if (kv) meta[kv[1].toLowerCase()] = kv[2].trim();
  }
  return { meta, body: src.slice(m[0].length) };
}

/** Fills `{{apps.<key>}}` with the detected path (or a clear "not found" note). */
export function fillAppPlaceholders(body: string, apps: DetectedApps | null): string {
  return body.replace(/\{\{\s*apps\.([a-z0-9_]+)\s*\}\}/gi, (_, key: string) => {
    const hit = apps?.apps[key.toLowerCase()];
    return hit?.path ? hit.path : NOT_FOUND;
  });
}

export function parseSkillFile(text: string, file: string, scope: Skill['scope'], apps: DetectedApps | null): Skill | null {
  const { meta, body } = parseFrontmatter(text);
  const name = (meta.name ?? path.basename(path.dirname(file))).trim().toLowerCase().replace(/[^a-z0-9._-]+/g, '-');
  if (!name) return null;
  const needs = parseList(meta.apps ?? '').map((a) => a.toLowerCase());
  const missing = needs.filter((key) => !apps?.apps[key]?.path);
  const verified = meta.verified && /^\d{4}-\d{2}-\d{2}/.test(meta.verified) ? meta.verified.slice(0, 10) : null;
  return {
    name,
    description: (meta.description ?? '').trim() || '(no description)',
    triggers: parseList(meta.triggers ?? '').map((t) => t.toLowerCase()),
    apps: needs,
    verified,
    version: Number(meta.version) > 0 ? Math.floor(Number(meta.version)) : 1,
    starter: /^(true|yes|1)$/i.test(meta.starter ?? ''),
    body: fillAppPlaceholders(body.trim(), apps),
    file,
    scope,
    available: missing.length === 0,
    missingApps: missing,
  };
}

function readSkillDir(dir: string, scope: Skill['scope'], apps: DetectedApps | null): Skill[] {
  let entries: fs.Dirent[];
  try {
    entries = fs.readdirSync(dir, { withFileTypes: true });
  } catch {
    return [];
  }
  const out: Skill[] = [];
  for (const e of entries) {
    if (!e.isDirectory() || e.name.startsWith('_') || e.name.startsWith('.')) continue;
    const file = path.join(dir, e.name, SKILL_FILE);
    let text: string;
    try {
      const stat = fs.statSync(file);
      if (!stat.isFile() || stat.size > MAX_SKILL_FILE_BYTES) continue;
      text = fs.readFileSync(file, 'utf8');
    } catch {
      continue;
    }
    const skill = parseSkillFile(text, file, scope, apps);
    if (skill) out.push(skill);
  }
  return out;
}

/** Global + project skills; a project skill replaces a global one with the same name. Sorted by name. */
export function loadSkills(opts: { dataDir: string | null; workspace: string | null; apps: DetectedApps | null }): Skill[] {
  const byName = new Map<string, Skill>();
  if (opts.dataDir) for (const s of readSkillDir(globalSkillsDir(opts.dataDir), 'global', opts.apps)) byName.set(s.name, s);
  if (opts.workspace) for (const s of readSkillDir(projectSkillsDir(opts.workspace), 'project', opts.apps)) byName.set(s.name, s);
  return [...byName.values()].sort((a, b) => a.name.localeCompare(b.name));
}

export function getSkill(skills: Skill[], name: string): Skill | undefined {
  const key = name.trim().toLowerCase().replace(/[\s_]+/g, '-');
  return skills.find((s) => s.name === key) ?? skills.find((s) => s.name.replace(/-/g, '') === key.replace(/-/g, ''));
}

// ───────── matching ─────────

function phraseHits(haystack: string, phrase: string): number {
  const p = phrase.trim().toLowerCase();
  if (!p) return 0;
  const esc = p.replace(/[.*+?^${}()|[\]\\]/g, '\\$&').replace(/\s+/g, '\\s+');
  const re = new RegExp(`(^|[^a-z0-9])${esc}(?=$|[^a-z0-9])`, 'i');
  return re.test(haystack) ? 1 : 0;
}

/** Score = number of distinct triggers (and the name) found in the text; longer phrases count a little more. */
export function scoreSkill(skill: Skill, text: string): number {
  const hay = text.toLowerCase();
  let score = 0;
  for (const t of new Set([skill.name.replace(/-/g, ' '), skill.name, ...skill.triggers])) {
    if (phraseHits(hay, t)) score += 1 + Math.min(1, t.split(/\s+/).length / 4);
  }
  return score;
}

/** The skills whose triggers appear in the task text, best first, at most `max`. */
export function matchSkills(skills: Skill[], text: string, max = MAX_MATCHED_SKILLS): Skill[] {
  if (!text.trim()) return [];
  return skills
    .map((s) => ({ s, score: scoreSkill(s, text) }))
    .filter((x) => x.score > 0)
    .sort((a, b) => b.score - a.score || Number(b.s.available) - Number(a.s.available) || a.s.name.localeCompare(b.s.name))
    .slice(0, max)
    .map((x) => x.s);
}

// ───────── the prompt block ─────────

const SKILLS_INTRO =
  '# Skills\nSkills are step-by-step procedures for this machine, written for tasks like the one you may be doing. When a task matches a skill, its full text is included below — follow its commands and paths literally before improvising, and run its checks. Other skills can be loaded with use_skill(name). If a skill\'s command fails on this machine, report the exact error and propose a fix in your final answer (the user keeps skills up to date).';

export function skillsIndex(skills: Skill[], maxBytes = MAX_SKILL_INDEX_BYTES): string {
  const lines = skills.map((s) => `- ${s.name} — ${s.description}${s.available ? '' : ` (NOT available: needs ${s.missingApps.join(', ')})`}`);
  let text = lines.join('\n');
  while (byteLength(text) > maxBytes && lines.length > 1) {
    lines.pop();
    text = `${lines.join('\n')}\n- … (more: use_skill lists nothing — ask the user to trim the skills folder)`;
  }
  return text;
}

/**
 * `# Skills` = intro + index (always) + the matched skills' bodies (each ≤ 8 KB, total ≤ 20 KB).
 * Null when there are no skills at all.
 */
export function skillsBlock(skills: Skill[], matched: Skill[], caps = { body: MAX_SKILL_BODY_BYTES, total: MAX_SKILLS_BLOCK_BYTES }): string | null {
  if (skills.length === 0) return null;
  const parts = [SKILLS_INTRO, `## Available skills\n${skillsIndex(skills)}`];
  let used = byteLength(parts.join('\n\n'));
  for (const s of matched) {
    const head = `## Skill: ${s.name}${s.available ? '' : ` — NOT AVAILABLE on this machine (missing: ${s.missingApps.join(', ')}); tell the user what to install`}${s.verified ? ` (last verified ${s.verified})` : ' (not yet verified on this machine)'}`;
    const body = fitBytes(s.body, caps.body);
    const section = `${head}\n${body}`;
    if (used + byteLength(section) + 2 > caps.total) break;
    parts.push(section);
    used += byteLength(section) + 2;
  }
  return parts.join('\n\n');
}

// ───────── starter skills ─────────

/** `<app>/resources/skills` or null when the app ships without them. */
export function starterSkillsDir(): string | null {
  const res = resourcesDir();
  if (!res) return null;
  const dir = path.join(res, 'skills');
  return fs.existsSync(dir) ? dir : null;
}

/**
 * Copies the shipped starter skills into `<dataDir>/skills/` when missing, and replaces an installed starter skill
 * when the shipped version is newer and the installed file still carries `starter: true` (user-edited copies that
 * dropped the flag are never touched). Returns the names installed or updated.
 */
export function installStarterSkills(dataDir: string, source: string | null = starterSkillsDir()): string[] {
  if (!source) return [];
  const target = globalSkillsDir(dataDir);
  fs.mkdirSync(target, { recursive: true });
  const done: string[] = [];
  let entries: fs.Dirent[];
  try {
    entries = fs.readdirSync(source, { withFileTypes: true });
  } catch {
    return [];
  }
  for (const e of entries) {
    if (!e.isDirectory()) continue;
    const from = path.join(source, e.name, SKILL_FILE);
    if (!fs.existsSync(from)) continue;
    const to = path.join(target, e.name, SKILL_FILE);
    const shipped = fs.readFileSync(from, 'utf8');
    const shippedVersion = Number(parseFrontmatter(shipped).meta.version) || 1;
    let write = !fs.existsSync(to);
    if (!write) {
      try {
        const { meta } = parseFrontmatter(fs.readFileSync(to, 'utf8'));
        write = /^(true|yes|1)$/i.test(meta.starter ?? '') && shippedVersion > (Number(meta.version) || 1);
      } catch {
        write = false;
      }
    }
    if (!write) continue;
    fs.mkdirSync(path.dirname(to), { recursive: true });
    fs.writeFileSync(to, shipped);
    done.push(e.name);
  }
  return done;
}

/** The text used for trigger matching: the latest user messages, newest last. */
export function taskTextOf(messages: ReadonlyArray<{ role: string; content?: unknown }>, max = 2): string {
  const users = messages.filter((m) => m.role === 'user' && typeof m.content === 'string').slice(-max);
  return users.map((m) => String(m.content)).join('\n');
}
