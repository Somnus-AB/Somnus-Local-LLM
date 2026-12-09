import type { ModelFit } from '../../server/system/fit';
import type { InstallsStatus } from '../../server/system/installs';
import type { SystemProfile } from '../../server/system/profile';
import { request } from './rest';

/** "This PC" (SPEC-PHASE3 §24): what this computer can run well, and getting Ollama and models onto it. */
export const systemApi = {
  profile: () => request<SystemProfile>('GET', '/api/system/profile', undefined, { timeoutMs: 30_000 }),
  installs: () => request<InstallsStatus>('GET', '/api/system/installs'),
  lookup: (name: string) =>
    request<{ name: string; sizeGb: number; fit: ModelFit }>('GET', `/api/system/models/lookup?name=${encodeURIComponent(name)}`, undefined, { timeoutMs: 30_000 }),
  pull: (name: string) => request<InstallsStatus>('POST', '/api/system/models/pull', { name }),
  installOllama: () => request<InstallsStatus>('POST', '/api/system/ollama/install', {}),
};
