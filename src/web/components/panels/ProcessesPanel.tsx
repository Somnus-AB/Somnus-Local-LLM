import { useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react';
import { ChevronRight, LoaderCircle, Square, Terminal } from 'lucide-react';
import { useShallow } from 'zustand/react/shallow';
import type { ProcessInfo, Session } from '../../../shared/protocol';
import { useApp } from '../../state/store';
import { formatDuration, formatRelativeTime } from '../../lib/format';

/**
 * Background processes started by the agent (start_process). The Terminal tab shows each one as a read-only log
 * sub-tab (`ProcessLogView`); `ProcessesPanel` is the Phase 1 list view, kept for compact overviews.
 */

const EMPTY_PROCESSES: ProcessInfo[] = [];
const POLL_MS = 2000;

export type ProcessState = 'running' | 'ok' | 'failed' | 'killed';

export function processStatus(p: ProcessInfo): { state: ProcessState; label: string } {
  if (p.status === 'running') return { state: 'running', label: 'Running' };
  if (p.status === 'killed') return { state: 'killed', label: 'Stopped' };
  if (p.exitCode === 0) return { state: 'ok', label: 'Exited (0)' };
  return { state: 'failed', label: p.exitCode == null ? 'Exited' : `Exited (${p.exitCode})` };
}

/** Re-render every `ms` while `active`. */
function useTick(ms: number, active: boolean) {
  const [, setTick] = useState(0);
  useEffect(() => {
    if (!active) return;
    const id = window.setInterval(() => setTick((t) => t + 1), ms);
    return () => window.clearInterval(id);
  }, [ms, active]);
}

/** Output tail of a process, refreshed every 2 s while it runs (and once more when it ends). */
function useProcessOutput(proc: ProcessInfo): { output: string | null; error: string | null } {
  const fetchProcessOutput = useApp((s) => s.fetchProcessOutput);
  const [output, setOutput] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const isRunning = proc.status === 'running';

  useEffect(() => {
    let cancelled = false;
    let timer: number | undefined;
    const load = async () => {
      try {
        const out = await fetchProcessOutput(proc.id);
        if (cancelled) return;
        setOutput(typeof out === 'string' ? out : '');
        setError(null);
      } catch (err) {
        if (cancelled) return;
        setError(err instanceof Error ? err.message : String(err));
      } finally {
        if (!cancelled && isRunning) timer = window.setTimeout(() => void load(), POLL_MS);
      }
    };
    void load();
    return () => {
      cancelled = true;
      if (timer !== undefined) window.clearTimeout(timer);
    };
  }, [proc.id, isRunning, fetchProcessOutput]);

  return { output, error };
}

function OutputPre({ output, className }: { output: string | null; className: string }) {
  const preRef = useRef<HTMLPreElement>(null);
  const stickToBottom = useRef(true);

  useLayoutEffect(() => {
    const pre = preRef.current;
    if (pre && stickToBottom.current) pre.scrollTop = pre.scrollHeight;
  }, [output]);

  return (
    <pre
      ref={preRef}
      className={className}
      onScroll={(e) => {
        const el = e.currentTarget;
        stickToBottom.current = el.scrollTop + el.clientHeight >= el.scrollHeight - 16;
      }}
    >
      {output === null ? (
        <span className="lc-proc-output-muted">Loading output…</span>
      ) : output ? (
        output
      ) : (
        <span className="lc-proc-output-muted">(no output yet)</span>
      )}
    </pre>
  );
}

function useStopProcess(proc: ProcessInfo) {
  const stopProcess = useApp((s) => s.stopProcess);
  const addToast = useApp((s) => s.addToast);
  const [stopping, setStopping] = useState(false);
  const stop = async () => {
    setStopping(true);
    try {
      await stopProcess(proc.id);
    } catch (err) {
      addToast('error', err instanceof Error ? err.message : String(err));
    } finally {
      setStopping(false);
    }
  };
  return { stopping, stop };
}

function StopButton({ proc, className }: { proc: ProcessInfo; className?: string }) {
  const { stopping, stop } = useStopProcess(proc);
  if (proc.status !== 'running') return null;
  return (
    <button
      type="button"
      className={className ?? 'lc-btn lc-btn-danger lc-proc-btn'}
      onClick={() => void stop()}
      disabled={stopping}
      title="Stop this process and its children"
    >
      {stopping ? (
        <LoaderCircle size={13} className="lc-spin" aria-hidden />
      ) : (
        <Square size={10} fill="currentColor" strokeWidth={0} aria-hidden />
      )}
      {stopping ? 'Stopping…' : 'Stop'}
    </button>
  );
}

function timingLabel(proc: ProcessInfo): string {
  if (proc.status === 'running') return `started ${formatRelativeTime(proc.startedAt)}`;
  return proc.endedAt ? `ran ${formatDuration(Math.max(0, proc.endedAt - proc.startedAt))}` : '';
}

/** Full-height, read-only log of one background process (a Terminal sub-tab). */
export function ProcessLogView({ proc }: { proc: ProcessInfo }) {
  const { output, error } = useProcessOutput(proc);
  const { state, label } = processStatus(proc);
  useTick(15000, proc.status === 'running');
  const timing = timingLabel(proc);

  return (
    <div className="lc-dt-proc" data-state={state}>
      <div className="lc-dt-proc-head">
        <span className="lc-dt-dot" data-state={state === 'ok' ? 'exited' : state} aria-hidden />
        <span className="lc-dt-proc-name" title={proc.name || proc.command}>
          {proc.name || proc.command}
        </span>
        <span className="lc-dt-tag">{proc.id}</span>
        <span className="lc-dt-proc-status">{label}</span>
        <span className="lc-dt-spacer" />
        <StopButton proc={proc} className="lc-dt-mini-btn is-danger" />
      </div>
      <div className="lc-dt-proc-meta">
        <code className="lc-dt-proc-command" title={`${proc.command}\n${proc.cwd}`}>
          {proc.command}
        </code>
        <span className="lc-dt-proc-facts">
          {proc.pid != null && <span>PID {proc.pid}</span>}
          {timing && <span>{timing}</span>}
          <span>Read-only log</span>
        </span>
      </div>
      {error && <div className="lc-proc-output-error">Couldn't load output: {error}</div>}
      <OutputPre output={output} className="lc-dt-proc-output" />
    </div>
  );
}

function ProcessOutput({ proc }: { proc: ProcessInfo }) {
  const { output, error } = useProcessOutput(proc);
  return (
    <div className="lc-proc-output-wrap">
      {error && <div className="lc-proc-output-error">Couldn't load output: {error}</div>}
      <OutputPre output={output} className="lc-proc-output" />
      {proc.status === 'running' && <div className="lc-proc-output-live">Live · refreshes every 2 s</div>}
    </div>
  );
}

function ProcessRow({ proc }: { proc: ProcessInfo }) {
  const [showOutput, setShowOutput] = useState(false);
  const { state, label } = processStatus(proc);
  useTick(15000, proc.status === 'running');
  const timing = timingLabel(proc);

  return (
    <div className="lc-proc" data-state={state}>
      <div className="lc-proc-head">
        <span className="lc-proc-dot" data-state={state} title={label} aria-label={label} />
        <span className="lc-proc-name" title={proc.name}>
          {proc.name || proc.command}
        </span>
        <span className="lc-badge lc-proc-id">{proc.id}</span>
        <span className="lc-proc-status">{label}</span>
      </div>
      <code className="lc-proc-command" title={`${proc.command}\n${proc.cwd}`}>
        {proc.command}
      </code>
      <div className="lc-proc-meta">
        {proc.pid != null && <span>pid {proc.pid}</span>}
        {timing && <span>{timing}</span>}
      </div>
      <div className="lc-proc-actions">
        <button
          type="button"
          className="lc-btn lc-btn-ghost lc-proc-btn"
          onClick={() => setShowOutput((v) => !v)}
          aria-expanded={showOutput}
        >
          <ChevronRight size={14} aria-hidden className="lc-proc-chevron" data-open={showOutput || undefined} />
          {showOutput ? 'Hide output' : 'View output'}
        </button>
        <StopButton proc={proc} />
      </div>
      {showOutput && <ProcessOutput proc={proc} />}
    </div>
  );
}

export function ProcessesPanel({ session }: { session: Session | null }) {
  const sessionId = session?.id ?? null;
  const processes = useApp(
    useShallow((s) => (sessionId ? s.processes.filter((p) => p.sessionId === sessionId) : EMPTY_PROCESSES)),
  );

  const sorted = useMemo(
    () =>
      [...processes].sort((a, b) => {
        const ar = a.status === 'running' ? 0 : 1;
        const br = b.status === 'running' ? 0 : 1;
        return ar - br || b.startedAt - a.startedAt;
      }),
    [processes],
  );

  if (sorted.length === 0) {
    return (
      <div className="lc-rp-empty">
        <Terminal size={26} aria-hidden className="lc-rp-empty-icon" />
        <div className="lc-rp-empty-title">No background processes</div>
        <div className="lc-rp-empty-text">
          Dev servers and watchers the agent starts in this session appear here. You can read their output or stop
          them.
        </div>
      </div>
    );
  }

  const runningCount = sorted.filter((p) => p.status === 'running').length;

  return (
    <div className="lc-procs">
      <div className="lc-procs-summary">
        {runningCount} running · {sorted.length - runningCount} finished
      </div>
      {sorted.map((p) => (
        <ProcessRow key={p.id} proc={p} />
      ))}
    </div>
  );
}
