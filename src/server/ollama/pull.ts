/**
 * Downloads a model through the local Ollama (`POST /api/pull`, streamed) and asks Ollama's public registry how big
 * a model is before downloading it. Used by This PC (any model) and the Library (the embedding model).
 */

/** Ollama model names: `name`, `name:tag`, or `namespace/name:tag` (lowercase, digits, `.`, `_`, `-`). */
const MODEL_NAME_RE = /^[a-z0-9][a-z0-9._-]*(\/[a-z0-9][a-z0-9._-]*)?(:[a-zA-Z0-9._-]+)?$/;
const REGISTRY = 'https://registry.ollama.ai';

export function isModelName(name: string): boolean {
  return name.length <= 120 && MODEL_NAME_RE.test(name);
}

/** Downloads the model, reporting progress 0–1. Resolves when Ollama reports success. */
export async function pullModel(baseUrl: string, model: string, onProgress: (fraction: number) => void, signal?: AbortSignal): Promise<void> {
  const res = await fetch(`${baseUrl}/api/pull`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ model, stream: true }),
    signal,
  });
  if (!res.ok || !res.body) {
    let detail = '';
    try {
      const body = (await res.json()) as { error?: unknown };
      if (typeof body.error === 'string') detail = `: ${body.error}`;
    } catch {
      /* not JSON */
    }
    throw new Error(`Downloading ${model} failed (HTTP ${res.status})${detail}`);
  }
  const decoder = new TextDecoder();
  let pending = '';
  let success = false;
  // Ollama reports each layer separately; the biggest layer (the weights) is what the user waits for.
  let bigTotal = 0;
  const reader = res.body.getReader();
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    pending += decoder.decode(value, { stream: true });
    let nl: number;
    while ((nl = pending.indexOf('\n')) >= 0) {
      const line = pending.slice(0, nl).trim();
      pending = pending.slice(nl + 1);
      if (!line) continue;
      const msg = JSON.parse(line) as { status?: string; total?: number; completed?: number; error?: string };
      if (msg.error) throw new Error(`Downloading ${model} failed: ${msg.error}`);
      if (msg.total && msg.completed !== undefined && msg.total >= bigTotal) {
        bigTotal = msg.total;
        onProgress(Math.min(1, msg.completed / msg.total));
      }
      if (msg.status === 'success') success = true;
    }
  }
  if (!success) throw new Error(`Downloading ${model} stopped before it finished.`);
  onProgress(1);
}

/**
 * Download size of a model in bytes, from the registry Ollama itself pulls from; null when the model or tag does
 * not exist. `qwen3` means `library/qwen3:latest`.
 */
export async function registrySize(model: string, signal?: AbortSignal): Promise<number | null> {
  if (!isModelName(model)) throw new Error(`"${model}" is not a model name like qwen3:8b.`);
  const [path, tag = 'latest'] = model.split(':');
  const repo = path.includes('/') ? path : `library/${path}`;
  const res = await fetch(`${REGISTRY}/v2/${repo}/manifests/${tag}`, {
    headers: { Accept: 'application/vnd.docker.distribution.manifest.v2+json' },
    signal,
  });
  if (res.status === 404) return null;
  if (!res.ok) throw new Error(`The Ollama registry answered HTTP ${res.status}.`);
  const manifest = (await res.json()) as { layers?: { size?: number }[]; config?: { size?: number } };
  const layers = (manifest.layers ?? []).reduce((sum, l) => sum + (Number(l.size) || 0), 0);
  return layers + (Number(manifest.config?.size) || 0);
}
