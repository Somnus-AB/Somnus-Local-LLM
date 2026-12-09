import { libraryService } from '../library/service';
import type { ToolDefinition, ToolResult } from './types';

/** `search_library`: search the user's own Library collections (local vector database) by meaning. */

export const searchLibraryTool: ToolDefinition<{ query?: string; limit?: number }> = {
  name: 'search_library',
  description:
    "Search the user's own Library by meaning: documents and folders they indexed, web pages they added (such as API documentation), " +
    'their past chats and sessions, and their training datasets. ' +
    'Use it when the answer may be in their own material, or to look up how an API or library they added works before writing code for it. ' +
    'Returns the closest text pieces with where they came from. ' +
    'Example: {"query": "how the invoice export handles VAT"}.',
  parameters: {
    type: 'object',
    properties: {
      query: { type: 'string', description: 'What you are looking for, in plain words (a question or a description works best).' },
      limit: { type: 'number', description: 'How many pieces to return (default 6, max 15).' },
    },
    required: ['query'],
  },
  permission: 'read',
  allowedInPlanMode: true,
  describe: (args) => `Search library: ${String(args?.query ?? '').trim().slice(0, 60)}`,
  async execute(args, ctx): Promise<ToolResult> {
    const query = String(args?.query ?? '').trim();
    if (!query) return { content: 'search_library needs {"query": "..."}.', isError: true };
    const library = libraryService();
    if (!library) return { content: 'The Library is not available in this session.' };
    if (!library.list().some((c) => c.chunks > 0)) {
      return { content: 'The Library is empty. The user can add folders, chats or datasets on the Library page.' };
    }
    const limit = Math.max(1, Math.min(15, Math.floor(Number(args?.limit) || 6)));
    // With collections connected to this chat/session/run, search only those (ids of deleted collections are skipped).
    const known = new Set(library.list().map((c) => c.id));
    const connected = (ctx.libraryIds ?? []).filter((id) => known.has(id));
    let hits;
    try {
      hits = await library.search(query, connected.length ? { limit, collectionIds: connected } : { limit });
    } catch (err) {
      return { content: `Library search failed: ${err instanceof Error ? err.message : String(err)}`, isError: true };
    }
    if (ctx.signal?.aborted) return { content: 'Stopped.', isError: true };
    if (hits.length === 0) {
      return { content: connected.length ? `Nothing in the connected Library collections matches "${query}".` : `Nothing in the Library matches "${query}".` };
    }
    return {
      content: hits
        .map((h, i) => `## ${i + 1}. ${h.ref}${h.location ? ` (${h.location})` : ''} · ${h.collectionName} · match ${Math.round(h.score * 100)}%\n${h.text}`)
        .join('\n\n'),
    };
  },
};
