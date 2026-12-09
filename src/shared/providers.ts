/**
 * Cloud model providers: the user can add their own API key for Anthropic, Azure AI Foundry, OpenAI or any
 * OpenAI-compatible service. Their models then appear in every model picker as `@<providerId>/<model>` and work in Chat,
 * Code and Reinforce like local models. Messages sent to these models leave the PC and are billed by the provider.
 * No key ships with Somnus.
 */

export type ProviderKind = 'anthropic' | 'openai';

/** How the key is sent: `Authorization: Bearer <key>` (OpenAI), `api-key: <key>` (Azure), `x-api-key` (Anthropic). */
export type ProviderAuth = 'bearer' | 'api-key' | 'x-api-key';

export interface ProviderView {
  /** Short id used in model names: `@<id>/<model>` (lower-case letters, digits, dashes) */
  id: string;
  kind: ProviderKind;
  /** Shown in the UI, e.g. "Anthropic", "Azure AI Foundry" */
  name: string;
  /** API base, e.g. https://api.anthropic.com or https://<resource>.openai.azure.com/openai/v1 */
  baseUrl: string;
  auth: ProviderAuth;
  /** Added as `?api-version=` to every request (older Azure endpoints need it); '' = none */
  apiVersion: string;
  /** Model (or Azure deployment) names to offer in the pickers */
  models: string[];
  /** Context window to assume for these models (tokens) */
  contextLength: number;
  enabled: boolean;
  /** A key is saved (it is never sent back to the page) */
  hasKey: boolean;
  /** Last 4 characters of the key, to tell keys apart */
  keyHint: string | null;
  /** The key is encrypted with the operating system's key store (Electron safeStorage); false = plain file */
  keyEncrypted: boolean;
}

export interface ProviderInput {
  id?: string;
  kind?: ProviderKind;
  name?: string;
  baseUrl?: string;
  auth?: ProviderAuth;
  apiVersion?: string;
  models?: string[];
  contextLength?: number;
  enabled?: boolean;
  /** New key; omit to keep the saved one, '' to remove it */
  apiKey?: string;
}

export interface ProviderPreset {
  label: string;
  description: string;
  input: Required<Omit<ProviderInput, 'apiKey' | 'enabled'>>;
  /** Where the user gets a key / finds the values */
  help: string;
}

export const PROVIDER_PRESETS: readonly ProviderPreset[] = [
  {
    label: 'Anthropic (Claude)',
    description: 'Claude models with an API key from the Anthropic Console.',
    input: { id: 'anthropic', kind: 'anthropic', name: 'Anthropic', baseUrl: 'https://api.anthropic.com', auth: 'x-api-key', apiVersion: '', models: [], contextLength: 200_000 },
    help: 'Create a key at console.anthropic.com → API keys. Click "Load models" to list the models your key can use.',
  },
  {
    label: 'Azure AI Foundry',
    description: 'Models you deployed in Azure AI Foundry (OpenAI-compatible endpoint).',
    input: {
      id: 'foundry',
      kind: 'openai',
      name: 'Azure AI Foundry',
      baseUrl: 'https://YOUR-RESOURCE.openai.azure.com/openai/v1',
      auth: 'api-key',
      apiVersion: '',
      models: [],
      contextLength: 128_000,
    },
    help: 'In the Foundry portal open your project → Models + endpoints. Copy the endpoint and key, and type your deployment names as the models. For Claude deployed in Foundry, use the Anthropic type with base URL https://YOUR-RESOURCE.services.ai.azure.com/anthropic.',
  },
  {
    label: 'OpenAI',
    description: 'GPT models with an OpenAI API key.',
    input: { id: 'openai', kind: 'openai', name: 'OpenAI', baseUrl: 'https://api.openai.com/v1', auth: 'bearer', apiVersion: '', models: [], contextLength: 128_000 },
    help: 'Create a key at platform.openai.com → API keys.',
  },
  {
    label: 'Other OpenAI-compatible',
    description: 'OpenRouter, LM Studio, vLLM, Groq, Mistral and other services with a /chat/completions API.',
    input: { id: 'custom', kind: 'openai', name: 'Custom', baseUrl: 'https://', auth: 'bearer', apiVersion: '', models: [], contextLength: 32_000 },
    help: 'Use the base URL that ends before /chat/completions.',
  },
];

/** Model names of cloud providers start with this, so they never clash with Ollama names. */
export const PROVIDER_MODEL_PREFIX = '@';

export function providerModelName(providerId: string, model: string): string {
  return `${PROVIDER_MODEL_PREFIX}${providerId}/${model}`;
}

export function parseProviderModel(name: string): { providerId: string; model: string } | null {
  if (!name.startsWith(PROVIDER_MODEL_PREFIX)) return null;
  const slash = name.indexOf('/');
  if (slash < 2 || slash === name.length - 1) return null;
  return { providerId: name.slice(1, slash), model: name.slice(slash + 1) };
}

export const PROVIDER_ID_RE = /^[a-z0-9][a-z0-9-]{0,30}$/;
