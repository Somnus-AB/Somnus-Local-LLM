import fs from 'node:fs';
import path from 'node:path';
import type { McpServerSpec, McpServerState, McpServerStatus, McpWorkspaceState } from '../../shared/mcp';
import type { GlobalSettings, Session } from '../../shared/protocol';
import type { ToolDefinition } from '../tools/types';
import { MCP_APPROVAL_NEEDED, mcpFingerprint, type McpApprovals } from './approvals';
import { McpClient, type McpClientOptions } from './client';
import { mcpConfigPath, readMcpConfig } from './config';
import { createMcpToolDefinition } from './tools';

/**
 * Starts the MCP servers of a workspace (`.mcp.json`), keeps them running while the app runs and offers their tools
 * to the workspace's Code sessions through a session tool provider (SPEC-PHASE3 §16).
 *
 * - `ensure(workspace)` reconciles the running servers with `.mcp.json` (added / removed / changed entries) and
 *   resolves once every start attempt finished; the agent loop awaits it before the first model call.
 * - The provider is synchronous: it returns the current tool list (identity-stable, so the loop's prompt cache
 *   holds) and kicks off `ensure` in the background for a workspace it has not seen.
 * - A server that exits is marked `failed` and started again by a later `ensure` after `restartBackoffMs`.
 */

export interface McpManagerOptions {
  /** Creates a client (tests inject fakes) */
  clientFactory?: (spec: McpServerSpec, opts: McpClientOptions) => McpClient;
  /** tools/call timeout (ms), default 120 000 */
  callTimeoutMs?: number;
  /** initialize / tools/list timeout (ms), default 20 000 */
  initTimeoutMs?: number;
  /** A failed server is not restarted more often than this (ms), default 15 000 */
  restartBackoffMs?: number;
  /** Environment for server processes (default process.env) */
  env?: NodeJS.ProcessEnv;
  log?: (line: string) => void;
  /** When set, a workspace's servers start only after the user approved its current `.mcp.json` (see approvals.ts). */
  approvals?: McpApprovals;
}

interface ServerEntry {
  spec: McpServerSpec;
  specKey: string;
  client: McpClient | null;
  status: McpServerStatus;
  error: string | null;
  startedAt: number | null;
  lastStartAt: number;
  calls: number;
  failures: number;
  tools: ToolDefinition[];
  starting: Promise<void> | null;
  logLines: string[];
}

interface WorkspaceEntry {
  workspace: string;
  configPath: string;
  configFound: boolean;
  configErrors: string[];
  configStamp: string;
  /** Fingerprint of the current server list, and whether the user allowed it */
  fingerprint: string;
  approved: boolean;
  servers: Map<string, ServerEntry>;
  /** Flattened tools of all ready servers; the array is replaced only when a server's tools change */
  tools: ToolDefinition[];
  ensuring: Promise<McpWorkspaceState> | null;
}

const MAX_LOG_LINES = 40;

function errorText(err: unknown): string {
  return err instanceof Error ? err.message : String(err);
}

export function workspaceKey(workspace: string): string {
  const resolved = path.resolve(workspace);
  return process.platform === 'win32' ? resolved.toLowerCase() : resolved;
}

export class McpManager {
  private readonly entries = new Map<string, WorkspaceEntry>();
  private closed = false;

  constructor(private readonly opts: McpManagerOptions = {}) {}

  /** Session tool provider (registerSessionToolProvider): the tools of the session's workspace. */
  readonly provider = (session: Session, settings: GlobalSettings): ToolDefinition[] => {
    if (this.closed || settings.enableMcpTools === false || !session.workspace) return [];
    const entry = this.entries.get(workspaceKey(session.workspace));
    if (!entry) {
      void this.ensure(session.workspace).catch(() => undefined);
      return [];
    }
    return entry.tools;
  };

  /** Current tools without starting anything. */
  peekTools(workspace: string): ToolDefinition[] {
    return this.entries.get(workspaceKey(workspace))?.tools ?? [];
  }

  /** Reconciles the workspace's servers with `.mcp.json` and waits for their start attempts. */
  async ensure(workspace: string, opts: { force?: boolean } = {}): Promise<McpWorkspaceState> {
    if (this.closed) return this.inspect(workspace);
    const key = workspaceKey(workspace);
    let entry = this.entries.get(key);
    if (!entry) {
      entry = {
        workspace: path.resolve(workspace),
        configPath: mcpConfigPath(path.resolve(workspace)),
        configFound: false,
        configErrors: [],
        configStamp: '',
        fingerprint: '',
        approved: !this.opts.approvals,
        servers: new Map(),
        tools: [],
        ensuring: null,
      };
      this.entries.set(key, entry);
    }
    if (entry.ensuring) {
      const state = await entry.ensuring;
      if (!opts.force) return state;
    }
    const current = entry;
    const run = this.sync(current, opts.force === true).finally(() => {
      if (current.ensuring === run) current.ensuring = null;
    });
    current.ensuring = run;
    return run;
  }

  /** `ensure` bounded by a timeout: the start continues in the background, the caller moves on. */
  async ensureWithin(workspace: string, timeoutMs: number): Promise<void> {
    let timer: NodeJS.Timeout | undefined;
    await Promise.race([
      this.ensure(workspace).then(
        () => undefined,
        () => undefined,
      ),
      new Promise<void>((resolve) => {
        timer = setTimeout(resolve, timeoutMs);
        timer.unref?.();
      }),
    ]);
    clearTimeout(timer);
  }

  /** State of a workspace without starting servers (reads `.mcp.json` when the workspace is unknown). */
  inspect(workspace: string): McpWorkspaceState {
    const entry = this.entries.get(workspaceKey(workspace));
    if (entry) return this.stateOf(entry);
    const ws = path.resolve(workspace);
    const cfg = readMcpConfig(ws, this.opts.env);
    return {
      workspace: ws,
      configPath: cfg.path,
      configFound: cfg.found,
      configErrors: cfg.errors,
      servers: cfg.servers.map((spec) => ({
        id: spec.id,
        command: spec.command,
        args: spec.args,
        status: 'stopped',
        pid: null,
        error: null,
        serverName: null,
        serverVersion: null,
        protocolVersion: null,
        instructions: null,
        tools: [],
        startedAt: null,
        calls: 0,
        failures: 0,
        log: '',
      })),
      toolCount: 0,
      approved: !this.opts.approvals || this.opts.approvals.isApproved(workspaceKey(ws), mcpFingerprint(cfg.servers)),
    };
  }

  /** The user allowed the workspace's current `.mcp.json`: remember it and start the servers. */
  async approve(workspace: string): Promise<McpWorkspaceState> {
    const ws = path.resolve(workspace);
    if (this.opts.approvals) {
      const cfg = readMcpConfig(ws, this.opts.env);
      this.opts.approvals.approve(workspaceKey(ws), mcpFingerprint(cfg.servers));
    }
    return this.ensure(ws, { force: true });
  }

  status(workspace: string): McpWorkspaceState {
    return this.inspect(workspace);
  }

  async restart(workspace: string, serverId: string): Promise<McpWorkspaceState> {
    const entry = this.entries.get(workspaceKey(workspace));
    const srv = entry?.servers.get(serverId);
    if (!entry || !srv) return this.ensure(workspace, { force: true });
    if (srv.starting) await srv.starting;
    await this.stopServer(srv);
    await this.startServer(entry, srv);
    this.rebuildTools(entry);
    return this.stateOf(entry);
  }

  async stopWorkspace(workspace: string): Promise<void> {
    const key = workspaceKey(workspace);
    const entry = this.entries.get(key);
    if (!entry) return;
    this.entries.delete(key);
    await Promise.all([...entry.servers.values()].map((srv) => this.stopServer(srv)));
    entry.tools = [];
  }

  async shutdown(): Promise<void> {
    this.closed = true;
    const all = [...this.entries.values()];
    this.entries.clear();
    await Promise.all(all.flatMap((entry) => [...entry.servers.values()].map((srv) => this.stopServer(srv))));
  }

  // ───────── internals ─────────

  private log(line: string): void {
    try {
      this.opts.log?.(line);
    } catch {
      /* ignore */
    }
  }

  private configStamp(file: string): string {
    try {
      const st = fs.statSync(file);
      return `${st.mtimeMs}:${st.size}`;
    } catch {
      return 'missing';
    }
  }

  private async sync(entry: WorkspaceEntry, force: boolean): Promise<McpWorkspaceState> {
    const now = Date.now();
    const stamp = this.configStamp(entry.configPath);
    const changed = force || stamp !== entry.configStamp;
    if (changed) {
      const cfg = readMcpConfig(entry.workspace, this.opts.env);
      entry.configStamp = stamp;
      entry.configFound = cfg.found;
      entry.configErrors = cfg.errors;
      entry.fingerprint = mcpFingerprint(cfg.servers);
      const wanted = new Map(cfg.servers.map((s) => [s.id, s]));
      for (const [id, srv] of [...entry.servers]) {
        const spec = wanted.get(id);
        if (!spec || JSON.stringify(spec) !== srv.specKey) {
          if (srv.starting) await srv.starting;
          await this.stopServer(srv);
          entry.servers.delete(id);
        }
      }
      for (const spec of cfg.servers) {
        if (!entry.servers.has(spec.id)) {
          entry.servers.set(spec.id, {
            spec,
            specKey: JSON.stringify(spec),
            client: null,
            status: 'stopped',
            error: null,
            startedAt: null,
            lastStartAt: 0,
            calls: 0,
            failures: 0,
            tools: [],
            starting: null,
            logLines: [],
          });
        }
      }
    }
    entry.approved = !this.opts.approvals || this.opts.approvals.isApproved(workspaceKey(entry.workspace), entry.fingerprint);
    if (!entry.approved) {
      // Never start programs from a .mcp.json the user has not allowed (a cloned project could run anything).
      for (const srv of entry.servers.values()) {
        if (srv.starting) await srv.starting;
        await this.stopServer(srv);
        srv.error = MCP_APPROVAL_NEEDED;
      }
      this.rebuildTools(entry);
      return this.stateOf(entry);
    }
    const backoff = this.opts.restartBackoffMs ?? 15_000;
    const starts: Promise<void>[] = [];
    for (const srv of entry.servers.values()) {
      if (srv.starting) {
        starts.push(srv.starting);
        continue;
      }
      if (srv.status === 'ready' && srv.client && !srv.client.exited) continue;
      if (srv.status === 'failed' && !force && now - srv.lastStartAt < backoff) continue;
      starts.push(this.startServer(entry, srv));
    }
    await Promise.all(starts);
    this.rebuildTools(entry);
    return this.stateOf(entry);
  }

  private startServer(entry: WorkspaceEntry, srv: ServerEntry): Promise<void> {
    if (this.closed) return Promise.resolve();
    srv.lastStartAt = Date.now();
    srv.status = 'starting';
    srv.error = null;
    srv.tools = [];
    srv.logLines = [];
    const factory = this.opts.clientFactory ?? ((spec, o) => new McpClient(spec, o));
    const client = factory(srv.spec, {
      cwd: entry.workspace,
      env: this.opts.env,
      requestTimeoutMs: this.opts.callTimeoutMs ?? 120_000,
      initTimeoutMs: this.opts.initTimeoutMs ?? 20_000,
      roots: [entry.workspace],
      onToolsChanged: () => {
        if (srv.client !== client || srv.status !== 'ready') return;
        srv.tools = this.toolsFor(srv);
        this.rebuildTools(entry);
        this.log(`${srv.spec.id}: tools changed (${srv.tools.length})`);
      },
      onLog: (level, text) => {
        srv.logLines.push(`[${level}] ${text}`);
        if (srv.logLines.length > MAX_LOG_LINES) srv.logLines.shift();
      },
      onExit: ({ error }) => {
        if (srv.client !== client) return;
        srv.client = null;
        srv.tools = [];
        if (srv.status !== 'stopped') {
          srv.status = 'failed';
          srv.error = error ?? 'exited';
          this.log(`${srv.spec.id}: ${srv.error}`);
        }
        this.rebuildTools(entry);
      },
    });
    srv.client = client;
    let attempt: Promise<void> | null = null;
    attempt = (async () => {
      try {
        await client.start();
        if (srv.client !== client) return;
        srv.status = 'ready';
        srv.startedAt = Date.now();
        srv.error = null;
        srv.tools = this.toolsFor(srv);
        this.log(`${srv.spec.id}: ready (${srv.tools.length} tools${client.serverInfo ? `, ${client.serverInfo.name} ${client.serverInfo.version}` : ''})`);
      } catch (err) {
        if (srv.client === client) {
          srv.status = 'failed';
          srv.error = errorText(err);
          srv.client = null;
          srv.tools = [];
        }
        this.log(`${srv.spec.id}: failed to start — ${errorText(err)}`);
      } finally {
        if (srv.starting === attempt) srv.starting = null;
      }
    })();
    srv.starting = attempt;
    return attempt;
  }

  private async stopServer(srv: ServerEntry): Promise<void> {
    srv.status = 'stopped';
    const client = srv.client;
    srv.client = null;
    srv.tools = [];
    if (client) await client.stop();
  }

  private toolsFor(srv: ServerEntry): ToolDefinition[] {
    const client = srv.client;
    if (!client) return [];
    return client.tools.map((tool) =>
      createMcpToolDefinition({
        serverId: srv.spec.id,
        tool,
        getClient: () => srv.client,
        serverName: client.serverInfo?.name ?? null,
        instructions: client.instructions,
        timeoutMs: this.opts.callTimeoutMs ?? 120_000,
        onCall: (ok) => {
          srv.calls++;
          if (!ok) srv.failures++;
        },
      }),
    );
  }

  private rebuildTools(entry: WorkspaceEntry): void {
    const next: ToolDefinition[] = [];
    const names = new Set<string>();
    for (const srv of entry.servers.values()) {
      for (const tool of srv.tools) {
        if (names.has(tool.name)) continue;
        names.add(tool.name);
        next.push(tool);
      }
    }
    const same = next.length === entry.tools.length && next.every((t, i) => t === entry.tools[i]);
    if (!same) entry.tools = next;
  }

  private stateOf(entry: WorkspaceEntry): McpWorkspaceState {
    const servers: McpServerState[] = [...entry.servers.values()].map((srv) => ({
      id: srv.spec.id,
      command: srv.spec.command,
      args: srv.spec.args,
      status: srv.status,
      pid: srv.client?.pid ?? null,
      error: srv.error,
      serverName: srv.client?.serverInfo?.name ?? null,
      serverVersion: srv.client?.serverInfo?.version ?? null,
      protocolVersion: srv.client?.protocolVersion ?? null,
      instructions: srv.client?.instructions ?? null,
      tools: srv.client?.tools ?? [],
      startedAt: srv.startedAt,
      calls: srv.calls,
      failures: srv.failures,
      log: [...srv.logLines, srv.client?.stderrTail(10) ?? ''].filter(Boolean).join('\n').slice(-4000),
    }));
    return {
      workspace: entry.workspace,
      configPath: entry.configPath,
      configFound: entry.configFound,
      configErrors: entry.configErrors,
      servers,
      toolCount: entry.tools.length,
      approved: entry.approved,
    };
  }
}
