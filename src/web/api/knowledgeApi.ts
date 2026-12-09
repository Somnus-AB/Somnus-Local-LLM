import { request } from './rest';

/** REST client for skills & knowledge (SPEC-PHASE3 §23, prefix /api/skills and /api/knowledge). */

export interface SkillInfo {
  name: string;
  description: string;
  triggers: string[];
  apps: string[];
  verified: string | null;
  version: number;
  starter: boolean;
  scope: 'global' | 'project';
  available: boolean;
  missingApps: string[];
  file: string;
  bytes: number;
}

export interface DetectedApp {
  path: string | null;
  version?: string | null;
  note?: string | null;
}

export interface SkillsResponse {
  skills: SkillInfo[];
  detected: { detectedAt: number; platform: string; apps: Record<string, DetectedApp> } | null;
  detectedLines: string[];
}

export interface KnowledgeCard {
  id: string;
  title: string;
  tags: string[];
  scope: string;
  source: string;
  confidence: number;
  verified: string | null;
  uses: number;
  created: string;
  body: string;
  file: string;
  status: 'live' | 'inbox';
  score?: number;
}

export interface CardEdit {
  title?: string;
  body?: string;
  tags?: string[];
  scope?: string;
  verified?: string | boolean | null;
}

const enc = encodeURIComponent;

export const knowledgeApi = {
  skills: (workspace: string | null) => request<SkillsResponse>('GET', `/api/skills${workspace ? `?workspace=${enc(workspace)}` : ''}`),
  detectApps: () => request<Pick<SkillsResponse, 'detected' | 'detectedLines'>>('POST', '/api/skills/detect', {}),
  cards: (q: string, workspace: string | null) =>
    request<{ cards: KnowledgeCard[] }>('GET', `/api/knowledge/cards?q=${enc(q)}${workspace ? `&workspace=${enc(workspace)}` : ''}`),
  inbox: () => request<{ cards: KnowledgeCard[] }>('GET', '/api/knowledge/inbox'),
  add: (card: { title: string; body: string; tags: string[]; scope: string }) => request<{ card: KnowledgeCard }>('POST', '/api/knowledge/cards', card),
  update: (id: string, edit: CardEdit) => request<{ card: KnowledgeCard }>('PUT', `/api/knowledge/cards/${enc(id)}`, edit),
  accept: (id: string, edit: CardEdit = {}) => request<{ card: KnowledgeCard }>('POST', `/api/knowledge/inbox/${enc(id)}/accept`, edit),
  remove: (id: string) => request<{ ok: true }>('DELETE', `/api/knowledge/cards/${enc(id)}`),
  distill: (sessionId: string, force = false) =>
    request<{ cards: KnowledgeCard[]; skipped?: string }>('POST', `/api/knowledge/distill/${enc(sessionId)}${force ? '?force=1' : ''}`, {}, { timeoutMs: 180_000 }),
};
