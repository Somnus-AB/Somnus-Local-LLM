import type { Effort, ModelArchitecture, ModelCapabilities, ModelInfo } from '../../shared/protocol';
import type { OllamaThink } from './types';

/** Model metadata mapping and effort → `think` resolution (SPEC.md §4.2–4.3). */

function baseName(name: string): string {
  return name.toLowerCase().replace(/^.*\//, '');
}

export function isGptOss(family: string, name: string): boolean {
  return family.toLowerCase() === 'gptoss' || baseName(name).startsWith('gpt-oss');
}

export function supportedEffortsFor(family: string, name: string, thinking: boolean): Effort[] {
  if (!thinking) return [];
  if (isGptOss(family, name)) return ['low', 'medium', 'high'];
  return ['off', 'low', 'medium', 'high'];
}

function positiveInt(v: unknown): number | null {
  const n = typeof v === 'string' ? Number(v) : v;
  return typeof n === 'number' && Number.isFinite(n) && n > 0 ? Math.floor(n) : null;
}

/** Reads `<arch>.context_length` from an /api/show `model_info` object. */
export function contextLengthFromModelInfo(modelInfo: unknown): number | null {
  if (!modelInfo || typeof modelInfo !== 'object') return null;
  const info = modelInfo as Record<string, unknown>;
  const arch = typeof info['general.architecture'] === 'string' ? (info['general.architecture'] as string) : null;
  if (arch) {
    const direct = positiveInt(info[`${arch}.context_length`]);
    if (direct) return direct;
  }
  for (const [key, value] of Object.entries(info)) {
    if (key.endsWith('.context_length') && !key.includes('original_context_length')) {
      const n = positiveInt(value);
      if (n) return n;
    }
  }
  return null;
}

function positiveNumber(v: unknown): number | null {
  if (Array.isArray(v)) {
    // per-layer values (some GGUFs store head_count_kv as an array) → the mean
    const nums = v.map(positiveNumber).filter((n): n is number => n !== null);
    return nums.length ? nums.reduce((a, b) => a + b, 0) / nums.length : null;
  }
  const n = typeof v === 'string' ? Number(v) : v;
  return typeof n === 'number' && Number.isFinite(n) && n > 0 ? n : null;
}

function architectureName(info: Record<string, unknown>): string | null {
  if (typeof info['general.architecture'] === 'string' && info['general.architecture']) return info['general.architecture'] as string;
  const key = Object.keys(info).find((k) => k.endsWith('.block_count'));
  return key ? key.slice(0, -'.block_count'.length) : null;
}

/**
 * Reads the attention geometry (`<arch>.block_count`, `<arch>.attention.head_count_kv`, `<arch>.attention.key_length`
 * or embedding_length / head_count) from an /api/show `model_info` object; null when any part is missing.
 */
export function architectureFromModelInfo(modelInfo: unknown): ModelArchitecture | null {
  if (!modelInfo || typeof modelInfo !== 'object') return null;
  const info = modelInfo as Record<string, unknown>;
  const arch = architectureName(info);
  if (!arch) return null;
  const layers = positiveNumber(info[`${arch}.block_count`]);
  const heads = positiveNumber(info[`${arch}.attention.head_count`]);
  const kvHeads = positiveNumber(info[`${arch}.attention.head_count_kv`]) ?? heads;
  const embedding = positiveNumber(info[`${arch}.embedding_length`]);
  const headDim = positiveNumber(info[`${arch}.attention.key_length`]) ?? (heads && embedding ? embedding / heads : null);
  if (!layers || !kvHeads || !headDim) return null;
  return { layers: Math.round(layers), kvHeads: Math.round(kvHeads * 100) / 100, headDim: Math.round(headDim) };
}

export function capabilitiesFromList(list: unknown): ModelCapabilities {
  const caps = Array.isArray(list) ? list.map((c) => String(c).toLowerCase()) : ['completion'];
  return {
    completion: caps.includes('completion'),
    tools: caps.includes('tools'),
    thinking: caps.includes('thinking'),
    vision: caps.includes('vision'),
  };
}

/** Maps one entry of GET /api/tags `models[]` (optionally merged with /api/show fields) to ModelInfo. */
export function mapTagToModelInfo(tag: any): ModelInfo {
  const t = tag && typeof tag === 'object' ? tag : {};
  const details = t.details && typeof t.details === 'object' ? t.details : {};
  const name = String(t.name ?? t.model ?? '');
  const family = String(details.family ?? (Array.isArray(details.families) ? details.families[0] : '') ?? '');
  const capabilities = capabilitiesFromList(t.capabilities);
  const contextLength = positiveInt(details.context_length) ?? contextLengthFromModelInfo(t.model_info);
  const architecture = architectureFromModelInfo(t.model_info);
  const isCloud = Boolean(t.remote_host) || /[:-]cloud$/i.test(name);
  const familyForEfforts =
    Array.isArray(details.families) && details.families.some((f: unknown) => String(f).toLowerCase() === 'gptoss')
      ? 'gptoss'
      : family;
  return {
    name,
    family,
    parameterSize: String(details.parameter_size ?? ''),
    quantization: String(details.quantization_level ?? ''),
    sizeBytes: typeof t.size === 'number' && Number.isFinite(t.size) ? t.size : 0,
    contextLength,
    architecture,
    capabilities,
    isCloud,
    modifiedAt: String(t.modified_at ?? ''),
    supportedEfforts: supportedEffortsFor(familyForEfforts, name, capabilities.thinking),
  };
}

/** Maps a POST /api/show response for `name` to ModelInfo (size is unknown there → 0). */
export function mapShowToModelInfo(name: string, show: any): ModelInfo {
  const s = show && typeof show === 'object' ? show : {};
  return mapTagToModelInfo({
    name,
    size: 0,
    modified_at: s.modified_at,
    details: s.details,
    capabilities: s.capabilities,
    model_info: s.model_info,
    remote_host: s.remote_host,
  });
}

/**
 * Effort → Ollama `think` value.
 * - unknown model / no thinking capability → undefined (omit `think`; a truthy value would be a 400)
 * - gpt-oss: off/low → 'low', medium → 'medium', high → 'high' (it can't stop thinking)
 * - others: off → false, otherwise the level string
 */
export function resolveThink(model: ModelInfo | null, effort: Effort): OllamaThink | undefined {
  if (!model || !model.capabilities.thinking) return undefined;
  if (isGptOss(model.family, model.name)) {
    return effort === 'medium' ? 'medium' : effort === 'high' ? 'high' : 'low';
  }
  if (effort === 'off') return false;
  if (effort === 'low' || effort === 'medium' || effort === 'high') return effort;
  return undefined;
}

export const DEFAULT_CONTEXT_WINDOW = 8192;
export const MIN_CONTEXT_WINDOW = 1024;

/** num_ctx to send: the session's context window clamped to the model's maximum when known. */
export function clampContextWindow(requested: number, model: ModelInfo | null): number {
  let n = Number.isFinite(requested) && requested > 0 ? Math.floor(requested) : DEFAULT_CONTEXT_WINDOW;
  if (model?.contextLength) n = Math.min(n, model.contextLength);
  return Math.max(MIN_CONTEXT_WINDOW, n);
}
