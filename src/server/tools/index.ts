import type { GlobalSettings, PermissionMode, Session } from '../../shared/protocol';
import type { OllamaToolSpec } from '../ollama/types';
import type { ToolDefinition } from './types';
import { browserTool } from './browser';
import { runCommandTool } from './command';
import { editFileTool, globTool, grepTool, listDirectoryTool, readFileTool, writeFileTool } from './fs';
import { takeScreenshotTool, viewImageTool } from './images';
import { askUserTool, todoWriteTool } from './interactive';
import { rememberTool, searchKnowledgeTool } from './knowledge';
import { searchLibraryTool } from './library';
import { listProcessesTool, readProcessOutputTool, startProcessTool, stopProcessTool } from './processes';
import { useSkillTool } from './skills';
import { terminalTool } from './terminal';
import { httpRequestTool } from './web';

/** Registry order is the order tools are presented to the model. */
const ALL_TOOLS: readonly ToolDefinition[] = [
  readFileTool,
  editFileTool,
  writeFileTool,
  listDirectoryTool,
  globTool,
  grepTool,
  runCommandTool,
  startProcessTool,
  readProcessOutputTool,
  stopProcessTool,
  listProcessesTool,
  terminalTool,
  httpRequestTool,
  browserTool,
  viewImageTool,
  takeScreenshotTool,
  todoWriteTool,
  askUserTool,
  useSkillTool,
  searchKnowledgeTool,
  rememberTool,
  searchLibraryTool,
];

const BY_NAME = new Map<string, ToolDefinition>(ALL_TOOLS.map((t) => [t.name, t]));
const BY_LOWER_NAME = new Map<string, ToolDefinition>(ALL_TOOLS.map((t) => [t.name.toLowerCase(), t]));

/** Settings flag that must be on for a tool to be offered (SPEC-PHASE2 settings: enable*Tools). */
type ToolToggle = 'enableTerminalTools' | 'enableBrowserTools' | 'enableVisionTools';

const TOOL_TOGGLES: Readonly<Record<string, ToolToggle>> = {
  [terminalTool.name]: 'enableTerminalTools',
  [browserTool.name]: 'enableBrowserTools',
  [viewImageTool.name]: 'enableVisionTools',
  [takeScreenshotTool.name]: 'enableVisionTools',
};

export function getAllTools(): ToolDefinition[] {
  return [...ALL_TOOLS];
}

/**
 * Exact name lookup; tolerates letter case and `-` instead of `_` (e.g. "Read_File", "read-file"). Finds every
 * registered tool, including ones disabled in Settings — the agent loop only executes tools from getToolsForMode.
 */
export function getTool(name: string): ToolDefinition | undefined {
  if (typeof name !== 'string') return undefined;
  return BY_NAME.get(name) ?? BY_LOWER_NAME.get(name.trim().toLowerCase().replace(/-/g, '_'));
}

/** True when Settings allow offering this tool (tools without a toggle are always enabled). */
export function isToolEnabled(tool: ToolDefinition, settings?: Partial<GlobalSettings> | null): boolean {
  const toggle = TOOL_TOGGLES[tool.name];
  if (!toggle || !settings) return true;
  return settings[toggle] !== false;
}

/**
 * Tools offered to the model: plan mode only exposes read-only/interactive tools (allowedInPlanMode); the terminal,
 * browser and vision tools are only offered when their Settings toggle is on. Without settings every tool is offered.
 */
export function getToolsForMode(mode: PermissionMode, settings?: Partial<GlobalSettings> | null): ToolDefinition[] {
  return ALL_TOOLS.filter((t) => (mode !== 'plan' || t.allowedInPlanMode) && isToolEnabled(t, settings));
}

/** Extra tools for particular sessions (e.g. the run_* tools of a Reinforce run operator, SPEC-PHASE3 §11.1). */
export type SessionToolProvider = (session: Session, settings: GlobalSettings) => ToolDefinition[];

const PROVIDERS: { provider: SessionToolProvider }[] = [];

/**
 * Registers a provider whose tools are added to a session's tool list (after the standard tools). Returns the
 * unregister function. Providers decide per session (they return [] for sessions they don't serve).
 */
export function registerSessionToolProvider(provider: SessionToolProvider): () => void {
  const slot = { provider };
  PROVIDERS.push(slot);
  return () => {
    const i = PROVIDERS.indexOf(slot);
    if (i >= 0) PROVIDERS.splice(i, 1);
  };
}

/**
 * Tools offered to a session: {@link getToolsForMode} for its permission mode and settings, plus the tools of every
 * registered provider (same plan-mode / settings gating). Names are unique: the first tool with a name wins, so a
 * provider can never replace a standard tool.
 */
export function getToolsForSession(session: Session, settings: GlobalSettings): ToolDefinition[] {
  const mode = session.settings.permissionMode;
  const tools = getToolsForMode(mode, settings);
  const names = new Set(tools.map((t) => t.name.toLowerCase()));
  for (const { provider } of [...PROVIDERS]) {
    let extra: ToolDefinition[];
    try {
      extra = provider(session, settings) ?? [];
    } catch (err) {
      console.error('[localclaude] a session tool provider failed:', err instanceof Error ? err.message : String(err));
      continue;
    }
    for (const tool of extra) {
      if (!tool || typeof tool.name !== 'string' || names.has(tool.name.toLowerCase())) continue;
      if (mode === 'plan' && !tool.allowedInPlanMode) continue;
      if (!isToolEnabled(tool, settings)) continue;
      names.add(tool.name.toLowerCase());
      tools.push(tool);
    }
  }
  return tools;
}

export function toOllamaTools(tools: ToolDefinition[]): OllamaToolSpec[] {
  return tools.map((t) => ({
    type: 'function',
    function: { name: t.name, description: t.description, parameters: t.parameters as unknown as Record<string, unknown> },
  }));
}
