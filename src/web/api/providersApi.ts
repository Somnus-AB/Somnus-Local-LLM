import type { ProviderInput, ProviderView } from '../../shared/providers';
import { request } from './rest';

/** Cloud model providers (server: src/server/routes/providers.ts). Keys are sent, never received. */

const enc = encodeURIComponent;

export const providersApi = {
  list: () => request<ProviderView[]>('GET', '/api/providers'),
  create: (input: ProviderInput) => request<ProviderView>('POST', '/api/providers', input),
  update: (id: string, input: ProviderInput) => request<ProviderView>('PUT', `/api/providers/${enc(id)}`, input),
  remove: (id: string) => request<{ ok: true }>('DELETE', `/api/providers/${enc(id)}`),
  models: (id: string) => request<{ models: string[] }>('POST', `/api/providers/${enc(id)}/models`, {}, { timeoutMs: 30_000 }),
  test: (id: string) => request<{ ok: boolean; message: string }>('POST', `/api/providers/${enc(id)}/test`, {}, { timeoutMs: 90_000 }),
};
