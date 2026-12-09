import { loadDetectedApps } from '../skills/detect';
import { getSkill, loadSkills, skillsConfig } from '../skills/index';
import type { ToolDefinition, ToolResult } from './types';

/** `use_skill(name)`: returns a skill's full procedure (SPEC-PHASE3 §23.1). Read-only, allowed in plan mode. */

interface Args {
  name?: string;
}

export const useSkillTool: ToolDefinition<Args> = {
  name: 'use_skill',
  description:
    'Load a skill: a step-by-step procedure for this machine (exact commands, paths and checks). Use it when a task matches a skill listed under "# Skills" in your instructions and its text is not already included. ' +
    'Example: {"name": "unity"}.',
  parameters: {
    type: 'object',
    properties: {
      name: { type: 'string', description: 'The skill name from the skills list, e.g. "unity", "houdini", "docker".' },
    },
    required: ['name'],
  },
  permission: 'read',
  allowedInPlanMode: true,
  describe: (args) => `Load skill ${String(args?.name ?? '').trim() || '?'}`,
  async execute(args, ctx): Promise<ToolResult> {
    const name = String(args?.name ?? '').trim();
    if (!name) return { content: 'use_skill needs {"name": "<skill>"}.', isError: true };
    const { dataDir } = skillsConfig();
    const apps = loadDetectedApps(dataDir);
    const skills = loadSkills({ dataDir, workspace: ctx.workspace, apps });
    const skill = getSkill(skills, name);
    if (!skill) {
      const names = skills.map((s) => s.name).join(', ') || '(none installed)';
      return { content: `No skill named "${name}". Available skills: ${names}.`, isError: true };
    }
    const head = `# Skill: ${skill.name} — ${skill.description}\n${skill.available ? '' : `NOT AVAILABLE on this machine (missing: ${skill.missingApps.join(', ')}). Tell the user what to install instead of running its commands.\n`}${skill.verified ? `Last verified on this machine: ${skill.verified}.` : 'Not yet verified on this machine — run its checks.'}\n\n`;
    return { content: head + skill.body };
  },
};
