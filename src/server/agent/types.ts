import type {
  GlobalSettings,
  FileAttachment,
  ImageAttachment,
  ModelInfo,
  PermissionDecision,
  PermissionRequest,
  RunFinishReason,
  RunStatus,
  ServerEvent,
  Session,
} from '../../shared/protocol';
import type { OllamaClient } from '../ollama/types';

/**
 * Contract between the run manager (src/server/runs.ts, owns sessions/WS) and the agent loop
 * (src/server/agent/loop.ts). See SPEC.md §5–§6.
 */
export interface RunContext {
  /** Live session object. The loop mutates session.messages / todos / lastUsage / title / allowRules in place. */
  session: Session;
  settings: GlobalSettings;
  /** Resolved info for session.settings.model (null if Ollama doesn't know it) */
  model: ModelInfo | null;
  ollama: OllamaClient;
  signal: AbortSignal;
  /** Broadcast an event to all clients */
  emit(event: ServerEvent): void;
  /** Update runtime status (emits session_state) */
  setStatus(status: RunStatus, detail?: string | null): void;
  /** Show a permission prompt and wait. Rejects with an AbortError if the run is aborted. */
  requestPermission(
    req: Omit<PermissionRequest, 'requestId' | 'sessionId'>,
  ): Promise<{ decision: PermissionDecision; feedback?: string }>;
  /** Show a question prompt (ask_user) and wait for the answer. Rejects with an AbortError on abort. */
  askQuestion(req: { toolCallId: string; question: string; options: string[] }): Promise<string>;
  /** Schedule a debounced save of the session to disk (and emits session_updated) */
  persist(): void;
}

export interface RunInput {
  text: string;
  images?: ImageAttachment[];
  files?: FileAttachment[];
}

export interface RunOutcome {
  reason: RunFinishReason;
  error?: string;
}

/** Implemented in loop.ts: appends the user message, runs model/tool turns until done. Never throws. */
export type RunSession = (ctx: RunContext, input: RunInput) => Promise<RunOutcome>;

/** Implemented in context.ts: summarizes older messages into a SummaryMessage (emits messages_replaced). */
export type CompactSession = (ctx: RunContext, opts?: { instructions?: string }) => Promise<void>;
