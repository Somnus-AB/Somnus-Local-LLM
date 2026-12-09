import { knowledgeStore } from '../knowledge/index';
import type { ToolDefinition, ToolResult } from './types';

/** `search_knowledge` and `remember` (SPEC-PHASE3 §23.2): what was learned on this machine, searchable and growable. */

export const searchKnowledgeTool: ToolDefinition<{ query?: string; limit?: number }> = {
  name: 'search_knowledge',
  description:
    'Search what Somnus already knows about this machine and its projects (paths, versions, commands that worked, past mistakes). Use it BEFORE guessing a path, port, flag or setup step. ' +
    'Example: {"query": "unity tests command line"}.',
  parameters: {
    type: 'object',
    properties: {
      query: { type: 'string', description: 'Plain words describing what you need, e.g. "where is blender installed" or "pytest fails on windows paths".' },
      limit: { type: 'number', description: 'How many cards (default 5, max 10).' },
    },
    required: ['query'],
  },
  permission: 'read',
  allowedInPlanMode: true,
  describe: (args) => `Search knowledge: ${String(args?.query ?? '').trim().slice(0, 60)}`,
  async execute(args, ctx): Promise<ToolResult> {
    const query = String(args?.query ?? '').trim();
    if (!query) return { content: 'search_knowledge needs {"query": "..."}.', isError: true };
    const store = knowledgeStore();
    if (!store) return { content: 'The knowledge store is not available in this session.' };
    const limit = Math.max(1, Math.min(10, Math.floor(Number(args?.limit) || 5)));
    const hits = store.search(query, { workspace: ctx.workspace, limit });
    if (hits.length === 0) return { content: `Nothing known yet about "${query}". When you find it out, keep it with remember.` };
    store.touch(hits.map((h) => h.card.id));
    return {
      content: hits
        .map(({ card }) => `## ${card.title} [${card.id}]${card.verified ? ` (verified ${card.verified})` : ''}${card.scope !== 'global' ? ' (this project)' : ''}\ntags: ${card.tags.join(', ') || '-'}\n${card.body}`)
        .join('\n\n'),
    };
  },
};

export const rememberTool: ToolDefinition<{ title?: string; body?: string; tags?: unknown; global?: boolean; verified?: boolean }> = {
  name: 'remember',
  description:
    'Save a fact or lesson about this machine/project for future tasks: a path, a version, a command that worked (with its exact text), an error and its fix. One card per fact; short and concrete. ' +
    'Example: {"title": "Blender runs scripts in background mode", "body": "\\"C:\\\\Program Files\\\\Blender Foundation\\\\Blender 5.1\\\\blender.exe\\" -b --python script.py -- args — exit 0 and \\"Blender quit\\" at the end", "tags": ["blender", "command"], "verified": true}.',
  parameters: {
    type: 'object',
    properties: {
      title: { type: 'string', description: 'Short title (what this is about).' },
      body: { type: 'string', description: 'The fact, with exact commands/paths/error text. Max ~2 KB.' },
      tags: { type: 'array', items: { type: 'string' }, description: 'Keywords for search, e.g. ["unity", "tests"].' },
      global: { type: 'boolean', description: 'true = applies to every project on this machine (default: this project only).' },
      verified: { type: 'boolean', description: 'true when you ran it and it worked just now.' },
    },
    required: ['title', 'body'],
  },
  permission: 'read',
  allowedInPlanMode: true,
  describe: (args) => `Remember: ${String(args?.title ?? '').trim().slice(0, 60)}`,
  async execute(args, ctx): Promise<ToolResult> {
    const store = knowledgeStore();
    if (!store) return { content: 'The knowledge store is not available in this session.', isError: true };
    try {
      const card = store.add({
        title: String(args?.title ?? ''),
        body: String(args?.body ?? ''),
        tags: Array.isArray(args?.tags) ? args.tags.map(String) : [],
        scope: args?.global ? 'global' : ctx.workspace || 'global',
        source: `agent:${ctx.sessionId}`,
        confidence: args?.verified ? 0.85 : 0.6,
        verified: args?.verified ? new Date().toISOString().slice(0, 10) : null,
      });
      return { content: `Saved card "${card.title}" [${card.id}] (${card.scope === 'global' ? 'all projects' : 'this project'}).` };
    } catch (e) {
      return { content: `Could not save: ${e instanceof Error ? e.message : String(e)}`, isError: true };
    }
  },
};
