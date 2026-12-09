import fs from 'node:fs';
import path from 'node:path';
import type { ChatMessage, Session } from '../../shared/protocol';
import type { OllamaClient } from '../ollama/types';
import { chatJson } from '../training/llm';
import { KnowledgeStore, knowledgeDir, type Card } from './index';

/**
 * Session-end distillation (SPEC-PHASE3 §23.2): a judge pass over a finished Code session proposes ≤ 5 knowledge cards
 * (what worked — with the exact command —, what failed and why, facts about this machine/project). Proposals go to the
 * inbox; nothing is injected until the user accepts them. One pass per session per message count (tracked on disk).
 */

export const MIN_TOOL_RESULTS_TO_DISTILL = 4;
export const MAX_DISTILL_CARDS = 5;
const MAX_TRANSCRIPT_CHARS = 14000;
const TRACK_FILE = '.distilled.json';

export interface DistillProposal {
  title: string;
  body: string;
  tags: string[];
  scope: 'project' | 'global';
  confidence: number;
}

const SYSTEM = `You extract reusable knowledge from a transcript of a coding agent working on the user's machine. Return ONLY JSON: {"cards": [{"title": "...", "body": "...", "tags": ["..."], "scope": "project"|"global", "confidence": 0.0-1.0}]}.
A card is one fact or lesson that would save time on a FUTURE task on this machine or project: an exact command that worked (quote it exactly, with its path), where a program or file is, a project convention (how it is run/tested/built), an error message and the fix that resolved it, a limit discovered (timeouts, ports in use, a tool that is not installed). scope "global" = true for every project on this machine (paths of programs, OS quirks); "project" = this project only.
Do NOT include: anything already obvious from the task text, speculation that was not verified, secrets or tokens, personal data, generic programming advice, or steps that failed without a resolution (unless the lesson is "X does not work because Y"). Max ${MAX_DISTILL_CARDS} cards, often fewer; zero is fine. Bodies ≤ 600 characters, concrete.`;

function short(s: string, n: number): string {
  const t = s.replace(/\s+/g, ' ').trim();
  return t.length > n ? `${t.slice(0, n)}…` : t;
}

/** A compact, model-readable transcript: user asks, tool calls with results (errors kept), final answers. */
export function transcriptOf(messages: readonly ChatMessage[], maxChars = MAX_TRANSCRIPT_CHARS): string {
  const lines: string[] = [];
  for (const m of messages) {
    if (m.role === 'user') lines.push(`USER: ${short(m.content, 800)}`);
    else if (m.role === 'assistant') {
      for (const c of m.toolCalls ?? []) lines.push(`CALL ${c.name} ${short(JSON.stringify(c.arguments ?? {}), 240)}`);
      if (m.content?.trim()) lines.push(`ASSISTANT: ${short(m.content, 900)}`);
    } else if (m.role === 'tool') lines.push(`RESULT(${m.status}) ${m.toolName}: ${short(m.content, m.status === 'error' ? 500 : 260)}`);
  }
  let text = lines.join('\n');
  if (text.length > maxChars) text = `${text.slice(0, maxChars / 3)}\n…\n${text.slice(-(maxChars * 2) / 3)}`;
  return text;
}

export function validateProposals(v: unknown): DistillProposal[] | null {
  const root = v && typeof v === 'object' ? (v as { cards?: unknown }) : null;
  const list = Array.isArray(root?.cards) ? root!.cards : Array.isArray(v) ? v : null;
  if (!list) return null;
  const out: DistillProposal[] = [];
  for (const raw of list) {
    if (!raw || typeof raw !== 'object') continue;
    const r = raw as Record<string, unknown>;
    const title = typeof r.title === 'string' ? r.title.trim() : '';
    const body = typeof r.body === 'string' ? r.body.trim() : '';
    if (!title || !body) continue;
    out.push({
      title: title.slice(0, 120),
      body: body.slice(0, 1200),
      tags: Array.isArray(r.tags) ? r.tags.map((t) => String(t)).slice(0, 8) : [],
      scope: r.scope === 'global' ? 'global' : 'project',
      confidence: typeof r.confidence === 'number' && r.confidence >= 0 && r.confidence <= 1 ? r.confidence : 0.6,
    });
    if (out.length >= MAX_DISTILL_CARDS) break;
  }
  return out;
}

function trackFile(dataDir: string): string {
  return path.join(knowledgeDir(dataDir), TRACK_FILE);
}
function readTrack(dataDir: string): Record<string, number> {
  try {
    return JSON.parse(fs.readFileSync(trackFile(dataDir), 'utf8')) as Record<string, number>;
  } catch {
    return {};
  }
}

export function toolResultCount(messages: readonly ChatMessage[]): number {
  return messages.filter((m) => m.role === 'tool').length;
}

/** True when the session did enough work and has not been distilled at this length before. */
export function shouldDistill(dataDir: string, session: Pick<Session, 'id' | 'mode' | 'messages' | 'origin'>): boolean {
  if (session.mode !== 'code' || session.origin) return false;
  if (toolResultCount(session.messages) < MIN_TOOL_RESULTS_TO_DISTILL) return false;
  return (readTrack(dataDir)[session.id] ?? -1) < session.messages.length;
}

export interface DistillDeps {
  ollama: OllamaClient;
  model: string;
  store: KnowledgeStore;
  signal?: AbortSignal;
  /** Test seam: replaces the model call */
  ask?: (system: string, user: string) => Promise<DistillProposal[]>;
}

/** Runs the judge pass and writes proposals to the inbox. Returns the cards written (empty when nothing worth keeping). */
export async function distillSession(session: Pick<Session, 'id' | 'workspace' | 'messages'>, deps: DistillDeps): Promise<Card[]> {
  const transcript = transcriptOf(session.messages);
  const existing = deps.store.live().slice(-60).map((c) => `- ${c.title}`).join('\n');
  const user = `Workspace: ${session.workspace ?? '(none)'}\n\nAlready known (do not repeat these):\n${existing || '- (nothing yet)'}\n\nTranscript:\n${transcript}`;
  const ask = deps.ask ?? (async (system: string, prompt: string) =>
    chatJson<DistillProposal[]>(
      deps.ollama,
      deps.model,
      [
        { role: 'system', content: system },
        { role: 'user', content: prompt },
      ],
      {
        type: 'object',
        properties: { cards: { type: 'array', items: { type: 'object', properties: { title: { type: 'string' }, body: { type: 'string' }, tags: { type: 'array', items: { type: 'string' } }, scope: { type: 'string', enum: ['project', 'global'] }, confidence: { type: 'number' } }, required: ['title', 'body'] } } },
        required: ['cards'],
      },
      { validate: validateProposals, retries: 1, temperature: 0.2, numPredict: 1200, numCtx: 16384, signal: deps.signal },
    ));
  const proposals = await ask(SYSTEM, user);
  const written: Card[] = [];
  for (const p of proposals) {
    try {
      written.push(deps.store.add({ title: p.title, body: p.body, tags: p.tags, scope: p.scope === 'global' || !session.workspace ? 'global' : session.workspace, source: `distill:${session.id}`, confidence: p.confidence }, 'inbox'));
    } catch {
      /* skip a bad proposal */
    }
  }
  const track = readTrack(deps.store.dataDir);
  track[session.id] = session.messages.length;
  fs.mkdirSync(knowledgeDir(deps.store.dataDir), { recursive: true });
  fs.writeFileSync(trackFile(deps.store.dataDir), JSON.stringify(track));
  return written;
}
