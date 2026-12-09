/**
 * LocalClaude shared contract — types used by BOTH the server (src/server) and the web UI (src/web).
 * Changing a shape here means updating both sides. Prefer adding optional fields over changing existing ones.
 */

import type { ReinforceRun } from './reinforce';
import type { DatasetInfo, TrainingEnvStatus, TrainingJob } from './training';

// ───────────────────────────── basics ─────────────────────────────

export type Mode = 'chat' | 'code';

/** Reasoning effort. Mapped to Ollama's `think` parameter by the server (SPEC.md §4.3). */
export type Effort = 'off' | 'low' | 'medium' | 'high';

/**
 * default     – read-only tools run freely; edits, commands and external network ask first
 * acceptEdits – file edits inside the workspace are auto-approved; commands/external network ask
 * plan        – read-only: edit/execute tools are refused; the model investigates and proposes a plan
 * bypass      – everything is auto-approved
 */
export type PermissionMode = 'default' | 'acceptEdits' | 'plan' | 'bypass';

export type PermissionDecision = 'allow_once' | 'allow_always' | 'deny';

// ───────────────────────────── models ─────────────────────────────

export interface ModelCapabilities {
  completion: boolean;
  tools: boolean;
  thinking: boolean;
  vision: boolean;
}

/** Attention geometry from /api/show `model_info` — sizes the KV cache (shared/modelFit.ts). */
export interface ModelArchitecture {
  /** `<arch>.block_count` */
  layers: number;
  /** `<arch>.attention.head_count_kv` (mean when it varies per layer) */
  kvHeads: number;
  /** `<arch>.attention.key_length`, else embedding_length / head_count */
  headDim: number;
}

export interface ModelInfo {
  /** Full Ollama name, e.g. "qwen3.6:latest" */
  name: string;
  family: string;
  /** e.g. "36.0B" */
  parameterSize: string;
  /** e.g. "Q4_K_M" */
  quantization: string;
  sizeBytes: number;
  /** Max context length the model supports (from Ollama details/model_info), null if unknown */
  contextLength: number | null;
  /** Attention geometry for the GPU-fit estimate; null / absent when /api/show did not say */
  architecture?: ModelArchitecture | null;
  capabilities: ModelCapabilities;
  /** Remote model served through ollama.com (name ends with ":cloud" or has remote_host) */
  isCloud: boolean;
  modifiedAt: string;
  /**
   * Effort levels this model accepts. [] when thinking is unsupported.
   * gpt-oss family: ['low','medium','high'] (thinking cannot be turned off). Others: ['off','low','medium','high'].
   */
  supportedEfforts: Effort[];
}

// ───────────────────────────── settings ─────────────────────────────

export interface SessionSettings {
  /** Ollama model name. May be '' if none chosen yet (sending is refused until set). */
  model: string;
  effort: Effort;
  /** num_ctx sent to Ollama */
  contextWindow: number;
  /** null = model default */
  temperature: number | null;
  /** Only meaningful in code mode */
  permissionMode: PermissionMode;
  /**
   * Library collections connected to this session (RAG): before each message is answered, the closest passages from
   * them are found and given to the model with the message. Missing/empty = none.
   */
  libraryIds?: string[];
}

/** A Library passage given to the model with a user message (RAG). The model cites it as [n]. */
export interface LibraryPassage {
  n: number;
  collectionName: string;
  /** File path, session title or "dataset #12" */
  ref: string;
  location: string | null;
  text: string;
  /** Cosine similarity 0–1 */
  score: number;
}

export interface GlobalSettings {
  /** Base URL of the Ollama server, default "http://127.0.0.1:11434" (or $OLLAMA_HOST) */
  ollamaUrl: string;
  defaultChatModel: string | null;
  defaultCodeModel: string | null;
  defaultEffort: Effort;
  defaultContextWindow: number;
  defaultPermissionMode: PermissionMode;
  /** Ollama keep_alive, e.g. "30m" */
  keepAlive: string;
  /** Max model calls per user message in code mode */
  maxAgentTurns: number;
  autoCompact: boolean;
  /** Fraction (0..1) of the context window at which auto-compaction triggers */
  compactThreshold: number;
  /** Default timeout for run_command */
  commandTimeoutMs: number;
  /** Default 'dark' (Somnus look) */
  theme: 'system' | 'light' | 'dark';
  /** Most recent first, max 10 */
  recentWorkspaces: string[];
  /** Extra user instructions appended to the chat system prompt */
  chatSystemPrompt: string;
  /** Extra user instructions appended to the code system prompt */
  codeSystemPrompt: string;
  /** Shell used by run_command/start_process */
  shell: 'powershell' | 'cmd' | 'bash';

  // ── Phase 2: vision / terminal / browser ──
  /** Vision model used for automatic image routing. null → auto: 'qwen3-vl:latest' if installed, else the first vision model */
  visionModel: string | null;
  /** Describe images with the vision model when the session model has no vision (default true) */
  autoVisionRouting: boolean;
  /** Offer the `terminal` tool (default true) */
  enableTerminalTools: boolean;
  /** Offer the `browser` tool (default true) */
  enableBrowserTools: boolean;
  /** Offer `view_image` and `take_screenshot` (default true) */
  enableVisionTools: boolean;
  /** Offer the tools of MCP servers declared in the project's `.mcp.json` as `<server>__<tool>` (default true, SPEC-PHASE3 §16) */
  enableMcpTools: boolean;
  /** auto: msedge → chrome (default 'auto') */
  browserChannel: 'auto' | 'msedge' | 'chrome';
  /** Absolute path of a Chromium-based browser executable; '' = use browserChannel (default '') */
  browserExecutablePath: string;
  /** Default true (the live view is shown inside the app) */
  browserHeadless: boolean;
  /** CSS pixels, default 1280×800 */
  browserViewport: { width: number; height: number };
  /** Auto-open the Terminal/Browser panel when the agent first uses it in a run (default true) */
  followAgentPanels: boolean;

  // ── Phase 3: training ──
  /**
   * Hugging Face access token (stored server-side only; never logged or broadcast).
   * GET /api/settings always returns '' here — use `huggingfaceTokenSet`.
   * PUT: a non-empty string stores it; '' leaves the stored token unchanged; `null` or `huggingfaceTokenSet: false`
   * clears it.
   */
  huggingfaceToken: string;
  /** Computed, read-only: true when a Hugging Face token is stored. */
  huggingfaceTokenSet: boolean;
  /** Default 'auto' */
  trainingDevice: 'auto' | 'gpu' | 'cpu';
}

// ───────────────────────────── images ─────────────────────────────

export interface ImageAttachment {
  name: string;
  mimeType: string;
  /** Raw base64 (NO "data:...;base64," prefix). '' once the server has stored the image (see UserMessage.imageRefs). */
  dataBase64: string;
}

/** A text file attached to a message (Chat and Code). Its text is kept with the message and given to the model. */
export interface FileAttachment {
  name: string;
  text: string;
  /** Size of the original file in bytes */
  size: number;
  /** True when the text was cut to the per-file limit */
  truncated?: boolean;
}

/** An image stored on disk by the server (`<dataDir>/images/<id>.<ext>`), served at `url`. */
export interface ImageRef {
  /** e.g. "img_ab12cd34ef567890" ('img_' + 16 hex) */
  id: string;
  /** "/api/images/<id>.<ext>" (served without the X-LocalClaude header so <img src> works) */
  url: string;
  /** image/png | image/jpeg | image/webp | image/gif */
  mimeType: string;
  width: number | null;
  height: number | null;
  source: 'user' | 'browser' | 'screen' | 'file';
  /** original path for 'file' images, page URL for 'browser' */
  origin: string | null;
}

/** What a vision model saw in an image (cached on the message that carries the image). */
export interface ImageDescription {
  imageId: string;
  model: string;
  text: string;
}

// ───────────────────────────── conversation ─────────────────────────────

export interface ToolCall {
  id: string;
  name: string;
  arguments: Record<string, unknown>;
}

export interface TodoItem {
  id: string;
  content: string;
  status: 'pending' | 'in_progress' | 'completed';
}

export type ProcessStatus = 'running' | 'exited' | 'killed';

export interface ProcessInfo {
  id: string;
  sessionId: string;
  name: string;
  command: string;
  cwd: string;
  status: ProcessStatus;
  exitCode: number | null;
  pid: number | null;
  startedAt: number;
  endedAt: number | null;
}

/** UI rendering hints for a tool result. `diff` is a unified diff (diff.createTwoFilesPatch output). */
export type ToolDisplay =
  | { kind: 'read'; path: string; startLine: number; endLine: number; totalLines: number }
  | { kind: 'diff'; path: string; diff: string; added: number; removed: number; created: boolean }
  | { kind: 'list'; path: string; count: number; truncated: boolean }
  | { kind: 'search'; pattern: string; path: string; matches: number; files: number; truncated: boolean }
  | {
      kind: 'command';
      command: string;
      cwd: string;
      exitCode: number | null;
      timedOut: boolean;
      durationMs: number;
      /** combined stdout/stderr, ANSI stripped, truncated for display */
      output: string;
    }
  | {
      kind: 'process';
      processId: string;
      name: string;
      command: string;
      status: ProcessStatus;
      exitCode: number | null;
      output: string;
    }
  | { kind: 'http'; method: string; url: string; status: number | null; durationMs: number; contentType: string | null }
  | { kind: 'todos'; todos: TodoItem[] }
  | { kind: 'question'; question: string; answer: string }
  | { kind: 'text'; text: string }
  /** view_image / take_screenshot. Tools return images: []; the agent loop fills in the saved refs. */
  | { kind: 'image'; images: ImageRef[]; caption: string | null }
  /** terminal tool: `screen` is clean rendered text (excerpt) */
  | { kind: 'terminal'; terminalId: string; name: string; action: string; input: string | null; screen: string }
  /** browser tool. Tools return screenshot: null; the agent loop fills in the saved ref for screenshot actions. */
  | {
      kind: 'browser';
      action: string;
      url: string | null;
      title: string | null;
      screenshot: ImageRef | null;
      consoleErrors: number;
      summary: string;
    };

interface BaseMessage {
  id: string;
  createdAt: number;
}

export interface UserMessage extends BaseMessage {
  role: 'user';
  content: string;
  /** Legacy inline attachments (Phase 1). New messages keep them with dataBase64 '' and use imageRefs. */
  images?: ImageAttachment[];
  /** Attachments stored by the server on send */
  imageRefs?: ImageRef[];
  /** Cached vision-model descriptions of imageRefs (auto routing) */
  imageDescriptions?: ImageDescription[];
  /** Text files attached to the message */
  files?: FileAttachment[];
  /** Passages found in the connected Library collections when the message was sent */
  library?: LibraryPassage[];
  /** Why no passages were added, in plain words (search failed, nothing close enough) */
  libraryNote?: string;
  /** The connected collections' own instructions for the model, as they were when the message was sent */
  libraryGuide?: { name: string; instructions: string }[];
}

export interface AssistantMessage extends BaseMessage {
  role: 'assistant';
  /** Visible answer text (tool-call markup stripped) */
  content: string;
  thinking: string;
  toolCalls: ToolCall[];
  model: string;
  /** false while streaming */
  complete: boolean;
  /** ms spent in the thinking phase, null if no thinking */
  thinkingMs: number | null;
  durationMs: number | null;
  usage: Usage | null;
  error: string | null;
  aborted: boolean;
}

export interface ToolResultMessage extends BaseMessage {
  role: 'tool';
  toolCallId: string;
  toolName: string;
  /** Exactly what the model sees */
  content: string;
  status: 'ok' | 'error' | 'denied' | 'aborted';
  display: ToolDisplay | null;
  durationMs: number;
  /** Images returned by the tool (saved by the agent loop) */
  images?: ImageRef[];
  /** Cached vision-model descriptions of `images` (auto routing) */
  imageDescriptions?: ImageDescription[];
}

/** Replaces older messages after compaction. Sent to the model as part of the system prompt. */
export interface SummaryMessage extends BaseMessage {
  role: 'summary';
  content: string;
  replacedCount: number;
}

/** UI-only notice (never sent to the model), e.g. "Context compacted", "Ollama unreachable". */
export interface NoticeMessage extends BaseMessage {
  role: 'notice';
  content: string;
  level: 'info' | 'warning' | 'error';
}

export type ChatMessage = UserMessage | AssistantMessage | ToolResultMessage | SummaryMessage | NoticeMessage;

export interface Usage {
  /** prompt_eval_count of the latest model call (≈ tokens currently in context) */
  promptTokens: number;
  /** eval_count of the latest model call */
  completionTokens: number;
  /** num_ctx used for that call */
  contextWindow: number;
  tokensPerSecond: number | null;
}

// ───────────────────────────── sessions ─────────────────────────────

/** Who created a session other than the user. Sessions with an origin are hidden from GET /api/sessions by default. */
export type SessionOrigin =
  | { kind: 'reinforce'; runId: string; iteration: number }
  /** hidden sessions that build / revise a data collector (SPEC-PHASE3 §10.2) */
  | { kind: 'collector'; collectorId: string; datasetId: string }
  /** the operator agent of a Reinforce run (SPEC-PHASE3 §11.1) */
  | { kind: 'reinforce_operator'; runId: string };

export interface Session {
  id: string;
  mode: Mode;
  title: string;
  createdAt: number;
  updatedAt: number;
  /** Absolute folder path. Required in code mode before a message can be sent. */
  workspace: string | null;
  settings: SessionSettings;
  messages: ChatMessage[];
  todos: TodoItem[];
  /** Permission rules granted with "allow always" (SPEC.md §8), e.g. "edit", "execute:npm test", "network:example.com" */
  allowRules: string[];
  lastUsage: Usage | null;
  /** Set for child sessions created by Reinforce runs; absent/null for user sessions */
  origin?: SessionOrigin | null;
}

export interface SessionSummary {
  id: string;
  mode: Mode;
  title: string;
  createdAt: number;
  updatedAt: number;
  workspace: string | null;
  model: string;
  messageCount: number;
  /** Present when the session has an origin (see Session.origin) */
  origin?: SessionOrigin | null;
  /** Library collections connected to the session (RAG) */
  libraryIds?: string[];
}

// ───────────────────────────── runtime ─────────────────────────────

export type RunStatus =
  | 'idle'
  | 'waiting_model' // request sent, no tokens yet (model loading / prompt processing)
  | 'thinking'
  | 'generating'
  | 'running_tool'
  | 'waiting_permission'
  | 'waiting_answer'
  | 'compacting'
  | 'analyzing_image'; // a vision model is describing images; statusDetail e.g. "with qwen3-vl:latest"

export type RunFinishReason = 'completed' | 'aborted' | 'error' | 'max_turns';

export interface PermissionRequest {
  requestId: string;
  sessionId: string;
  toolCallId: string;
  toolName: string;
  args: Record<string, unknown>;
  /** e.g. "Run command" / "Edit file" */
  title: string;
  /** e.g. the command line or the file path */
  description: string;
  /** Diff preview for edits, etc. */
  preview: ToolDisplay | null;
  /** e.g. "Always allow `npm test` commands in this session" */
  alwaysAllowLabel: string;
}

export interface QuestionRequest {
  requestId: string;
  sessionId: string;
  toolCallId: string;
  question: string;
  options: string[];
}

export interface SessionRuntimeState {
  sessionId: string;
  running: boolean;
  status: RunStatus;
  /** e.g. "npm test" while running a tool */
  statusDetail: string | null;
  pendingPermission: PermissionRequest | null;
  pendingQuestion: QuestionRequest | null;
  /** when the current run started */
  startedAt: number | null;
}

// ───────────────────────────── terminals & browser (Phase 2) ─────────────────────────────

export interface TerminalInfo {
  /** "t1", "t2", … */
  id: string;
  sessionId: string;
  name: string;
  cwd: string;
  shell: GlobalSettings['shell'];
  pid: number | null;
  status: 'running' | 'exited';
  exitCode: number | null;
  createdBy: 'agent' | 'user';
  cols: number;
  rows: number;
  createdAt: number;
}

export interface ConsoleEntry {
  /** Increments per session */
  id: number;
  level: 'log' | 'info' | 'warning' | 'error' | 'pageerror' | 'network';
  text: string;
  url: string | null;
  line: number | null;
  timestamp: number;
}

export interface BrowserTab {
  index: number;
  url: string;
  title: string;
  active: boolean;
}

export interface BrowserState {
  sessionId: string;
  open: boolean;
  url: string | null;
  title: string | null;
  loading: boolean;
  tabs: BrowserTab[];
  viewport: { width: number; height: number };
  /** error + pageerror + network entries */
  consoleErrorCount: number;
  lastAgentActionAt: number | null;
  error: string | null;
}

/** x/y are CSS pixels in the page viewport (the client scales from the displayed frame). */
export type BrowserInputEvent =
  | { type: 'mouse'; action: 'down' | 'up' | 'move'; x: number; y: number; button: 'left' | 'right' | 'middle'; clickCount: number }
  | { type: 'wheel'; x: number; y: number; deltaX: number; deltaY: number }
  | { type: 'key'; action: 'down' | 'up'; key: string; code: string; text?: string; modifiers: number }
  | { type: 'text'; text: string };

/** Commands the UI can send for a session's browser (`screenshot` replies with `browser_screenshot`). */
export type BrowserCommand = 'back' | 'forward' | 'reload' | 'close' | 'screenshot';

// ───────────────────────────── WebSocket protocol (path: /ws) ─────────────────────────────

export type ClientMessage =
  /** Ask for a session_state snapshot (send when opening a session / after reconnect) */
  | { type: 'subscribe'; sessionId: string }
  | { type: 'send'; sessionId: string; text: string; images?: ImageAttachment[]; files?: FileAttachment[] }
  | { type: 'abort'; sessionId: string }
  /** Immediately end the run (SPEC-PHASE3 §1.2) — use when `abort` did not finish the run */
  | { type: 'force_stop'; sessionId: string }
  | { type: 'permission_response'; sessionId: string; requestId: string; decision: PermissionDecision; feedback?: string }
  | { type: 'question_response'; sessionId: string; requestId: string; answer: string }
  | { type: 'ping' }
  // ── terminals ──
  | { type: 'terminal_create'; sessionId: string; cwd?: string; name?: string; cols?: number; rows?: number }
  | { type: 'terminal_input'; terminalId: string; data: string }
  | { type: 'terminal_resize'; terminalId: string; cols: number; rows: number }
  | { type: 'terminal_close'; terminalId: string }
  // ── browser ──
  | { type: 'browser_watch'; sessionId: string; watching: boolean }
  | { type: 'browser_navigate'; sessionId: string; url: string }
  | { type: 'browser_command'; sessionId: string; command: BrowserCommand }
  | { type: 'browser_input'; sessionId: string; event: BrowserInputEvent };

/** Events are broadcast to every connected client (browser_frame only to clients watching that session). */
export type ServerEvent =
  | { type: 'session_state'; state: SessionRuntimeState }
  | { type: 'message_added'; sessionId: string; message: ChatMessage }
  /** Incremental text to APPEND to an assistant message */
  | { type: 'message_delta'; sessionId: string; messageId: string; thinking?: string; content?: string }
  /** Full replacement of a message (e.g. assistant message finished, tool calls parsed) */
  | { type: 'message_updated'; sessionId: string; message: ChatMessage }
  /** After compaction or clear */
  | { type: 'messages_replaced'; sessionId: string; messages: ChatMessage[] }
  /** Live stdout/stderr of a running tool call (ANSI stripped) */
  | { type: 'tool_output'; sessionId: string; toolCallId: string; chunk: string }
  | { type: 'todos_updated'; sessionId: string; todos: TodoItem[] }
  | { type: 'usage'; sessionId: string; usage: Usage }
  | { type: 'run_finished'; sessionId: string; reason: RunFinishReason; error?: string }
  | { type: 'session_updated'; summary: SessionSummary }
  | { type: 'session_deleted'; sessionId: string }
  | { type: 'processes_updated'; processes: ProcessInfo[] }
  | { type: 'error'; sessionId?: string; message: string }
  | { type: 'pong' }
  // ── terminals ──
  /** Raw pty data (ANSI kept, for xterm) */
  | { type: 'terminal_output'; terminalId: string; data: string }
  | { type: 'terminals_updated'; terminals: TerminalInfo[] }
  // ── browser ──
  | { type: 'browser_state'; state: BrowserState }
  /** base64 JPEG screencast frame */
  | { type: 'browser_frame'; sessionId: string; data: string; width: number; height: number }
  | { type: 'browser_console'; sessionId: string; entry: ConsoleEntry }
  /** Reply to `browser_command` screenshot (sent to the requesting client) */
  | { type: 'browser_screenshot'; sessionId: string; image: ImageRef }
  // ── reinforce ──
  /** Throttled ≤ 2/s per run */
  | { type: 'reinforce_updated'; run: ReinforceRun }
  | { type: 'reinforce_deleted'; runId: string }
  /** LIVE runs (SPEC-PHASE3 §9.1): new/updated steps + metrics, batched ≤ 2/s per run */
  | {
      type: 'reinforce_live_steps';
      runId: string;
      steps: import('./reinforce').LiveStep[];
      metrics: import('./reinforce').LiveMetrics;
    }
  // ── training ──
  | { type: 'training_env'; status: TrainingEnvStatus }
  /** Throttled ≤ 1/s per job */
  | { type: 'training_updated'; job: TrainingJob }
  /** jobId is a training job id, or 'env' for environment setup output */
  | { type: 'training_log'; jobId: string | 'env'; chunk: string }
  | { type: 'dataset_updated'; dataset: DatasetInfo }
  | { type: 'dataset_deleted'; datasetId: string }
  // ── data collectors (SPEC-PHASE3 §10.2) ──
  | { type: 'collector_updated'; collector: import('./collector').DataCollector }
  | { type: 'collector_deleted'; collectorId: string }
  /** Knowledge cards proposed from a finished Code session, waiting in the inbox (SPEC-PHASE3 §23.2) */
  | { type: 'knowledge_inbox'; sessionId: string; count: number; titles: string[] };

// ───────────────────────────── REST types (prefix /api) ─────────────────────────────

export interface OllamaStatus {
  ok: boolean;
  url: string;
  version: string | null;
  error: string | null;
}

export interface CreateSessionRequest {
  mode: Mode;
  workspace?: string | null;
  settings?: Partial<SessionSettings>;
  title?: string;
}

export interface UpdateSessionRequest {
  title?: string;
  workspace?: string | null;
  settings?: Partial<SessionSettings>;
}

export interface BrowseEntry {
  name: string;
  path: string;
  isDirectory: boolean;
}

export interface BrowseResult {
  /** Absolute path that was listed ('' when listing roots/drives) */
  path: string;
  parent: string | null;
  /** Directories only, sorted by name */
  entries: BrowseEntry[];
  /** Drive roots on Windows (e.g. ["C:\\", "D:\\"]) or ["/"] */
  roots: string[];
  home: string;
}

export interface FileSuggestion {
  /** Workspace-relative path with forward slashes */
  path: string;
  isDirectory: boolean;
}

/** GET /api/terminals/:id/buffer */
export interface TerminalBufferResponse {
  /** Last ≤ 256 KB of raw pty data for xterm replay */
  data: string;
}

/** GET /api/browser/:sessionId */
export interface BrowserInfoResponse {
  state: BrowserState;
  console: ConsoleEntry[];
}

export interface ApiErrorBody {
  error: string;
}

/** Every REST request from the web UI must send this header (CSRF / DNS-rebinding protection). */
export const CLIENT_HEADER = 'X-LocalClaude';

// ───────────────────────────── Phase 3 feature contracts ─────────────────────────────

export type {
  ReinforcePhase,
  ReinforceStatus,
  ReinforceCheck,
  ReinforceConfig,
  ReinforceCheckResult,
  ReinforceScore,
  ReinforceIteration,
  ReinforceRun,
  ReinforceRunSummary,
  CreateReinforceRunRequest,
  UpdateReinforceRunRequest,
  RestoreReinforceRequest,
  ReinforceSuggestRequest,
  ReinforceSuggestion,
} from './reinforce';

export type {
  TrainingEnvStatus,
  DatasetKind,
  DatasetSource,
  ClaudeProjectInfo,
  DatasetInfo,
  ChatExample,
  PreferenceExample,
  TrainingMethod,
  TrainingHyper,
  RLConfig,
  TrainingJobConfig,
  TrainingPhase,
  TrainingMetricPoint,
  TrainingRound,
  TrainingSample,
  TrainingJob,
  TrainingResumePoint,
  CompareResult,
  SetupTrainingEnvRequest,
  CreateDatasetRequest,
  AddDatasetSourceRequest,
  AddDatasetExamplesRequest,
  DatasetExamplesPage,
  CreateTrainingJobRequest,
  CompareRequest,
  HfDatasetHit,
  HfDatasetInfo,
  HfModelHit,
} from './training';
