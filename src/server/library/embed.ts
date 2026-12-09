/**
 * Talks to Ollama for the Library: embeddings (`POST /api/embed`) and "is the model installed" (`GET /api/tags`).
 * Kept apart from the chat client so the many test fakes of OllamaClient stay unchanged.
 */

export type EmbedKind = 'document' | 'query';

export interface Embedder {
  /** One vector per text, same order. */
  embed(texts: string[], kind: EmbedKind, signal?: AbortSignal): Promise<number[][]>;
}

/** Texts per request: large enough to keep the GPU busy, small enough to stay well under request limits. */
const BATCH = 32;

/** nomic-embed-text is trained with task prefixes; using them noticeably improves search quality. */
function withPrefix(model: string, text: string, kind: EmbedKind): string {
  if (!/nomic-embed/i.test(model)) return text;
  return `${kind === 'query' ? 'search_query' : 'search_document'}: ${text}`;
}

async function ollamaError(res: Response, what: string): Promise<Error> {
  let detail = '';
  try {
    const body = (await res.json()) as { error?: unknown };
    if (typeof body.error === 'string') detail = body.error;
  } catch {
    /* not JSON */
  }
  return new Error(`${what} failed (HTTP ${res.status})${detail ? `: ${detail}` : ''}`);
}

export function ollamaEmbedder(baseUrl: () => string, model: string): Embedder {
  return {
    async embed(texts, kind, signal) {
      const out: number[][] = [];
      for (let i = 0; i < texts.length; i += BATCH) {
        const input = texts.slice(i, i + BATCH).map((t) => withPrefix(model, t, kind));
        const res = await fetch(`${baseUrl()}/api/embed`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ model, input, truncate: true }),
          signal,
        });
        if (!res.ok) throw await ollamaError(res, `Embedding with ${model}`);
        const body = (await res.json()) as { embeddings?: unknown };
        const vectors = Array.isArray(body.embeddings) ? (body.embeddings as number[][]) : [];
        if (vectors.length !== input.length) throw new Error(`Ollama returned ${vectors.length} embeddings for ${input.length} texts.`);
        out.push(...vectors);
      }
      return out;
    },
  };
}

/** True when Ollama lists the model (with or without the `:latest` tag). */
export async function modelInstalled(baseUrl: string, model: string, signal?: AbortSignal): Promise<boolean> {
  const res = await fetch(`${baseUrl}/api/tags`, { signal });
  if (!res.ok) throw await ollamaError(res, 'Listing Ollama models');
  const body = (await res.json()) as { models?: { name?: string }[] };
  const bare = model.replace(/:latest$/, '');
  return (body.models ?? []).some((m) => m.name === model || m.name === `${bare}:latest` || m.name === bare);
}

// The one-time download goes through the shared Ollama pull (also used by This PC).
export { pullModel } from '../ollama/pull';
