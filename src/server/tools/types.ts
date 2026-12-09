import type { GlobalSettings, ImageRef, PermissionMode, TodoItem, ToolDisplay } from '../../shared/protocol';

/** Contract for agent tools (implemented in src/server/tools/*). See SPEC.md §7 and §8, SPEC-PHASE2.md §P2. */

export interface JsonSchemaObject {
  type: 'object';
  properties: Record<string, unknown>;
  required?: string[];
}

export interface ToolContext {
  sessionId: string;
  /** Absolute workspace path; relative tool paths resolve against it */
  workspace: string;
  signal: AbortSignal;
  settings: GlobalSettings;
  /** Stream live output (e.g. command stdout) to the UI. Already ANSI-stripped text is preferred. */
  onOutput(chunk: string): void;
  /** Ask the user a question (ask_user tool). Rejects if the run is aborted. */
  askUser(question: string, options: string[]): Promise<string>;
  /** Replace the session todo list (todo_write tool) */
  setTodos(todos: TodoItem[]): void;
  /** Max characters of `ToolResult.content` to hand to the model (truncate beyond this, keep head+tail) */
  maxOutputChars: number;
  /** Library collections connected to this session (search_library stays inside them when there are any) */
  libraryIds?: string[];
}

/** An image produced by a tool. The agent loop stores it (vision/images.ts saveImage) → ToolResultMessage.images. */
export interface ToolImage {
  /** Raw bytes or base64 (no data: prefix) */
  data: Buffer | string;
  mimeType: string;
  source: ImageRef['source'];
  /** original file path ('file') or page URL ('browser') */
  origin?: string | null;
}

export interface ToolResult {
  /** Text given to the model */
  content: string;
  isError?: boolean;
  /** For display kinds `image` / `browser` return images: [] / screenshot: null — the loop fills in the saved refs. */
  display?: ToolDisplay | null;
  /** Images for the model (attached directly for vision models, otherwise described by the vision router) */
  images?: ToolImage[];
}

/**
 * read        – no side effects (read_file, list_directory, glob, grep, read_process_output, list_processes, stop_process, todo_write)
 * edit        – modifies files (write_file, edit_file)
 * execute     – runs programs (run_command, start_process)
 * network     – http_request
 * interactive – ask_user
 * screen      – captures the user's screen (take_screenshot target screen): bypass → allow, otherwise ask (plan mode too)
 */
export type PermissionClass = 'read' | 'edit' | 'execute' | 'network' | 'interactive' | 'screen';

/** Dynamic per-call permission class & details (ToolDefinition.permissionTarget). */
export interface PermissionTarget {
  cls: PermissionClass;
  /** network: the URL whose host is checked */
  url?: string;
  /** read/edit: the target path */
  path?: string;
  /** execute: the command line (rule prefix derived from it unless `rule` is given) */
  command?: string;
  /** Rule string for "allow always", e.g. "execute:terminal", "network:example.com", "screen", "browser-eval" */
  rule?: string;
  /** "Always allow …" label for the prompt */
  label?: string;
  /** Prompt description (defaults to describe(args)) */
  description?: string;
  /**
   * When set, this call is refused in plan mode with this reason even though the tool is allowedInPlanMode and the
   * class would allow it (e.g. browser click/type/press/eval are 'read' but must not run in plan mode).
   */
  planModeDenyReason?: string;
}

export interface ToolDefinition<A = any> {
  name: string;
  /** Description shown to the model — precise and example-driven */
  description: string;
  parameters: JsonSchemaObject;
  permission: PermissionClass;
  /** Allowed in plan mode? (read / interactive tools, todo_write) */
  allowedInPlanMode: boolean;
  /** Short human label for UI/permission prompts, e.g. "Edit src/app.ts", "Run npm test" */
  describe(args: A): string;
  /** Optional preview for the permission prompt (e.g. the diff an edit would make). Must not modify anything. */
  preview?(args: A, ctx: ToolContext): Promise<ToolDisplay | null>;
  /**
   * Optional dynamic permission class for this call (e.g. the browser tool returns 'network' for navigating to an
   * external URL, 'read' for a click on an already-open page). checkPermission uses it instead of `permission`.
   */
  permissionTarget?(args: A, ctx: { sessionId: string; workspace: string }): PermissionTarget;
  execute(args: A, ctx: ToolContext): Promise<ToolResult>;
  /** Origin of a dynamic tool (MCP servers, SPEC-PHASE3 §16); standard tools leave it undefined. */
  source?: { kind: 'mcp'; server: string; tool: string; serverName?: string | null; instructions?: string | null };
}

// ───────── permissions (implemented in ./permissions.ts) ─────────

export interface PermissionCheckInput {
  /** The calling session (passed to ToolDefinition.permissionTarget, e.g. to look up the session's open page) */
  sessionId?: string;
  tool: ToolDefinition;
  args: Record<string, unknown>;
  mode: PermissionMode;
  /** absolute workspace path */
  workspace: string;
  /** session.allowRules */
  allowRules: string[];
}

export type PermissionVerdict =
  | { action: 'allow' }
  | { action: 'deny'; reason: string }
  | {
      action: 'ask';
      /** e.g. "Run command" */
      title: string;
      /** e.g. the command line / file path / URL */
      description: string;
      /** Rule string added to session.allowRules if the user picks "allow always" */
      alwaysAllowRule: string;
      /** e.g. "Always allow `npm test` commands in this session" */
      alwaysAllowLabel: string;
    };
