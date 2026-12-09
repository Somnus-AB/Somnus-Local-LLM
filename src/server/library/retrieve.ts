import type { LibraryPassage } from '../../shared/protocol';
import type { LibraryService } from './service';

/**
 * RAG for Chat and Code: when a session has Library collections connected (`settings.libraryIds`), the closest passages
 * to each new message are found before the model answers and stored on the message, so the model sees the same
 * passages on every later turn and the UI can show them as sources.
 */

/** Passages per message. Small local models do better with a few good passages than many weak ones. */
export const RAG_PASSAGES = 5;
/** Passages less similar than this are left out (nomic-embed-text cosine; unrelated text is usually below 0.4). */
export const RAG_MIN_SCORE = 0.45;
/** One passage is cut to this many characters. */
const RAG_PASSAGE_CHARS = 2_400;
/** The search is given up after this long (the embedding model may still be loading). */
const RAG_TIMEOUT_MS = 45_000;

export interface Retrieval {
  passages: LibraryPassage[];
  note: string | null;
  /** Instructions of the collections that gave passages */
  guide: { name: string; instructions: string }[];
}

export async function retrievePassages(
  library: LibraryService | null,
  collectionIds: readonly string[] | undefined,
  query: string,
): Promise<Retrieval | null> {
  const wanted = [...new Set(collectionIds ?? [])];
  if (wanted.length === 0 || !query.trim()) return null;
  if (!library) return { passages: [], note: 'The Library is not available, so no passages were added.', guide: [] };
  const known = new Set(library.list().map((c) => c.id));
  const ids = wanted.filter((id) => known.has(id));
  if (ids.length === 0) return { passages: [], note: 'The connected Library collections no longer exist.', guide: [] };
  let hits;
  try {
    let timer: NodeJS.Timeout | undefined;
    hits = await Promise.race([
      library.search(query.slice(0, 4000), { collectionIds: ids, limit: RAG_PASSAGES * 2 }),
      new Promise<never>((_, reject) => {
        timer = setTimeout(() => reject(new Error('the search took too long')), RAG_TIMEOUT_MS);
      }),
    ]).finally(() => clearTimeout(timer));
  } catch (err) {
    return { passages: [], note: `Library search failed: ${err instanceof Error ? err.message : String(err)}`, guide: [] };
  }
  const close = hits.filter((h) => h.score >= RAG_MIN_SCORE).slice(0, RAG_PASSAGES);
  if (close.length === 0) return { passages: [], note: 'Nothing in the connected Library collections was close enough to this message.', guide: [] };
  const used = [...new Set(close.map((h) => h.collectionId))];
  return {
    guide: library.guidance(used),
    passages: close.map((h, i) => ({
      n: i + 1,
      collectionName: h.collectionName,
      ref: h.ref,
      location: h.location,
      text: h.text.length > RAG_PASSAGE_CHARS ? `${h.text.slice(0, RAG_PASSAGE_CHARS)}…` : h.text,
      score: Math.round(h.score * 1000) / 1000,
    })),
    note: null,
  };
}

/** Default guidance, used when a collection has no instructions of its own. */
export const DEFAULT_LIBRARY_GUIDANCE =
  "Passages from the user's own Library that may help with this message. Use them when they are relevant and cite " +
  'them like [1]. If they do not answer the question, say so rather than guessing.';

/** The passages as the model sees them, after the user's text. */
export function withLibrary(
  text: string,
  passages: readonly LibraryPassage[] | undefined,
  guide: readonly { name: string; instructions: string }[] = [],
): string {
  if (!passages?.length) return text;
  const rules = guide.length ? `\n\nInstructions for these collections:\n${guide.map((g) => `- ${g.name}: ${g.instructions}`).join('\n')}` : '';
  const blocks = passages.map((p) => {
    const where = `${p.ref}${p.location ? `, ${p.location}` : ''}`.replace(/[<>]/g, "'");
    return `[${p.n}] ${where}\n${p.text}`;
  });
  return `${text}\n\n<library_context>\n${DEFAULT_LIBRARY_GUIDANCE}${rules}\n\n${blocks.join('\n\n')}\n</library_context>`;
}
