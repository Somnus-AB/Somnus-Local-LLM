import { useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react';
import { clsx } from 'clsx';
import { ChevronDown, Hammer, LoaderCircle, Play, RotateCw, Settings2, Square, TriangleAlert } from 'lucide-react';
import type { ReinforceRun, Session } from '../../../../shared/protocol';
import { ENVIRONMENT_LOG_TAIL, reinforceApi } from '../../../api/reinforceApi';
import { socket } from '../../../api/ws';
import { errorMessage } from '../../../lib/format';
import { envBusyKey, useReinforce } from '../../../state/reinforceStore';
import { useApp } from '../../../state/store';
import { CopyButton } from '../../messages';
import { ProcessesPanel } from '../../panels/ProcessesPanel';
import TerminalPanel from '../../panels/TerminalPanel';
import { codeChangeView, envButtons, environmentRows, latestBuilderSession, type EnvProcessRow } from './environmentLogic';
import { useOperatorSession } from './operatorSession';

type ConsoleTab = 'environment' | 'operator' | 'builder';

/** Output view refresh while it is visible. */
export const ENV_LOG_POLL_MS = 2000;

/**
 * CONSOLES tab of a run chat (§11.4): the managed environment processes (status, START / STOP / RESTART, live output)
 * and the terminals / background processes of the operator session and of the active builder session.
 */
export function RunConsoles({ run }: { run: ReinforceRun }) {
  const [tab, setTab] = useState<ConsoleTab>('environment');
  const builder = useMemo(() => latestBuilderSession(run), [run]);
  const tabs: { id: ConsoleTab; label: string }[] = [
    { id: 'environment', label: 'Environment' },
    { id: 'operator', label: 'Operator' },
    { id: 'builder', label: builder ? `Builder · ${builder.label}` : 'Builder' },
  ];

  return (
    <div className="lc-rf-consoles">
      <div className="lc-rf-tabs lc-rf-consoles-tabs" role="tablist" aria-label="Consoles">
        {tabs.map((t) => (
          <button
            key={t.id}
            type="button"
            role="tab"
            id={`lc-rf-con-tab-${t.id}`}
            aria-selected={tab === t.id}
            aria-controls="lc-rf-con-body"
            tabIndex={tab === t.id ? 0 : -1}
            className="lc-rf-tab"
            data-selected={tab === t.id || undefined}
            onClick={() => setTab(t.id)}
            onKeyDown={(e) => {
              if (e.key !== 'ArrowLeft' && e.key !== 'ArrowRight') return;
              e.preventDefault();
              const i = tabs.findIndex((x) => x.id === tab);
              const next = tabs[(i + (e.key === 'ArrowRight' ? 1 : tabs.length - 1)) % tabs.length].id;
              setTab(next);
              document.getElementById(`lc-rf-con-tab-${next}`)?.focus();
            }}
          >
            {t.label}
          </button>
        ))}
      </div>
      <div className="lc-rf-consoles-body" id="lc-rf-con-body" role="tabpanel" aria-labelledby={`lc-rf-con-tab-${tab}`}>
        {tab === 'environment' ? (
          <EnvironmentConsole run={run} />
        ) : tab === 'operator' ? (
          run.operatorSessionId ? (
            <SessionConsole key={run.operatorSessionId} sessionId={run.operatorSessionId} source="operator" />
          ) : (
            <p className="lc-rf-consoles-empty">
              The operator session starts with the first chat message, or when the run has managed environment processes.
            </p>
          )
        ) : builder ? (
          <SessionConsole key={builder.sessionId} sessionId={builder.sessionId} source="builder" />
        ) : (
          <p className="lc-rf-consoles-empty">No builder session yet. It appears when the run builds its first version.</p>
        )}
      </div>
    </div>
  );
}

// ───────────────────────────── managed environment ─────────────────────────────

function EnvironmentConsole({ run }: { run: ReinforceRun }) {
  const rows = useMemo(() => environmentRows(run.config.environment, run.environment), [run.config.environment, run.environment]);
  const busyAll = useReinforce((s) => s.envBusy[envBusyKey(run.id, null)]);
  const store = useReinforce.getState;

  if (rows.length === 0) {
    return (
      <div className="lc-rf-consoles-empty">
        <p>
          No managed environment. Add the programs this run needs (for example the local server behind its feed) and the
          run starts them, waits until they are ready and restarts them when they crash.
        </p>
        <button
          type="button"
          className="lc-rf-btn lc-rf-btn-sm"
          onClick={() => {
            store().openPanel('settings');
            window.requestAnimationFrame(() =>
              document.getElementById('lc-rf-form-s-environment')?.scrollIntoView({ block: 'start', behavior: 'smooth' }),
            );
          }}
        >
          <Settings2 size={12} aria-hidden="true" />
          Add in settings
        </button>
      </div>
    );
  }

  return (
    <div className="lc-rf-envcon">
      <div className="lc-rf-envcon-head">
        <span className="lc-rf-eyebrow">Managed environment</span>
        <span className="lc-rf-mono-faint">
          {rows.length} {rows.length === 1 ? 'process' : 'processes'}
        </span>
        {rows.length > 1 && (
          <span className="lc-rf-envcon-all">
            <button type="button" className="lc-rf-btn lc-rf-btn-sm lc-rf-btn-ghost" disabled={!!busyAll} onClick={() => void store().environmentAction(run.id, 'start')}>
              Start all
            </button>
            <button type="button" className="lc-rf-btn lc-rf-btn-sm lc-rf-btn-ghost" disabled={!!busyAll} onClick={() => void store().environmentAction(run.id, 'restart')}>
              Restart all
            </button>
            <button type="button" className="lc-rf-btn lc-rf-btn-sm lc-rf-btn-ghost" disabled={!!busyAll} onClick={() => void store().environmentAction(run.id, 'stop')}>
              Stop all
            </button>
          </span>
        )}
      </div>
      {rows.map((row) => (
        <EnvProcessCard key={row.id} runId={run.id} row={row} defaultOpen={rows.length <= 2} />
      ))}
    </div>
  );
}

function EnvProcessCard({ runId, row, defaultOpen }: { runId: string; row: EnvProcessRow; defaultOpen: boolean }) {
  const busy = useReinforce((s) => s.envBusy[envBusyKey(runId, row.id)] ?? s.envBusy[envBusyKey(runId, null)]);
  const [open, setOpen] = useState(defaultOpen);
  const { spec, state, view } = row;
  const buttons = envButtons(state);
  const store = useReinforce.getState;
  const outputId = `lc-rf-env-out-${row.id}`;
  const restarts = state?.restarts ?? 0;
  // §14.2: the server reports code under the process's root that changed after it started.
  const code = codeChangeView(state);
  const hotReload = spec?.hotReload === true;
  const canRebuild = !!spec && buttons.rebuild && !hotReload;

  return (
    <article
      className={clsx('lc-rf-env', `is-${view.tone}`, code && 'is-code-changed')}
      aria-label={`${row.name}: ${view.chip.toLowerCase()}${code ? ', code changed since start' : ''}`}
    >
      <header className="lc-rf-env-head">
        <span className={clsx('lc-rf-env-dot', `is-${view.tone}`)} aria-hidden="true" />
        <span className="lc-rf-env-name" title={row.name}>
          {row.name}
        </span>
        <span className={clsx('lc-rf-env-chip', `is-${view.tone}`)}>
          {busy && <LoaderCircle size={10} className="lc-spin" aria-hidden="true" />}
          {view.chip}
        </span>
        {code && (
          <span className="lc-rf-env-chip is-warning lc-rf-env-code" title={code.title} data-testid="code-changed">
            {code.chip}
            {code.sub && <span className="lc-rf-env-code-sub">· {code.sub}</span>}
          </span>
        )}
        {hotReload && (
          <span className="lc-rf-env-chip" title="Reloads code by itself — never restarted for code changes">
            Hot reload
          </span>
        )}
        {restarts > 0 && (
          <span className="lc-rf-mono-faint">
            {restarts} {restarts === 1 ? 'restart' : 'restarts'}
          </span>
        )}
        <span className="lc-rf-env-actions">
          <button
            type="button"
            className="lc-rf-btn lc-rf-btn-sm"
            disabled={!!busy || !spec || !buttons.start}
            onClick={() => void store().environmentAction(runId, 'start', row.id)}
          >
            <Play size={11} aria-hidden="true" />
            Start
          </button>
          <button
            type="button"
            className="lc-rf-btn lc-rf-btn-sm"
            disabled={!!busy || !buttons.stop}
            title={buttons.stopHint ?? undefined}
            onClick={() => void store().environmentAction(runId, 'stop', row.id)}
          >
            <Square size={10} aria-hidden="true" />
            Stop
          </button>
          <button
            type="button"
            className="lc-rf-btn lc-rf-btn-sm"
            disabled={!!busy || !spec || !buttons.restart}
            title={buttons.stopHint ?? undefined}
            onClick={() => void store().environmentAction(runId, 'restart', row.id)}
          >
            <RotateCw size={11} aria-hidden="true" />
            Restart
          </button>
          {spec && !hotReload && (
            <button
              type="button"
              className={clsx('lc-rf-btn lc-rf-btn-sm', code && 'lc-rf-btn-primary')}
              disabled={!!busy || !canRebuild}
              title={
                buttons.stopHint ??
                (spec.buildCommand
                  ? `Runs "${spec.buildCommand}" and restarts it where its code changed`
                  : 'Restarts it where its code changed (no build command set)')
              }
              onClick={() => void store().environmentAction(runId, 'rebuild', row.id)}
              data-testid="env-rebuild"
            >
              <Hammer size={11} aria-hidden="true" />
              Rebuild
            </button>
          )}
        </span>
      </header>

      {spec ? (
        <code className="lc-rf-env-cmd" title={spec.command}>
          <span className="lc-rf-env-prompt" aria-hidden="true">
            {spec.cwd ? `${spec.cwd} $` : '$'}
          </span>{' '}
          {spec.command || '—'}
        </code>
      ) : (
        <p className="lc-rf-hint">Removed from the settings; it stops at the next phase boundary.</p>
      )}

      {(spec?.readyUrl || spec?.readyPattern || spec?.buildCommand || state?.pid) && (
        <dl className="lc-rf-env-facts">
          {spec?.readyUrl && (
            <div>
              <dt>Ready URL</dt>
              <dd>
                <span className="lc-rf-mono">{spec.readyUrl}</span>
                <CopyButton text={spec.readyUrl} label="Copy ready URL" size={12} />
              </dd>
            </div>
          )}
          {spec?.readyPattern && (
            <div>
              <dt>Ready when</dt>
              <dd className="lc-rf-mono">{spec.readyPattern}</dd>
            </div>
          )}
          {spec?.buildCommand && (
            <div>
              <dt>Build</dt>
              <dd className="lc-rf-mono">{spec.buildCommand}</dd>
            </div>
          )}
          {state?.pid ? (
            <div>
              <dt>PID</dt>
              <dd className="lc-rf-mono">{state.pid}</dd>
            </div>
          ) : null}
        </dl>
      )}

      {state?.error && (
        <div className="lc-rf-callout is-error" role="alert">
          <TriangleAlert size={14} aria-hidden="true" />
          <span className="lc-rf-env-error">{state.error}</span>
        </div>
      )}

      <button type="button" className="lc-rf-env-toggle" aria-expanded={open} aria-controls={outputId} onClick={() => setOpen((v) => !v)}>
        <ChevronDown size={12} className={clsx('lc-rf-tcard-caret', open && 'is-open')} aria-hidden="true" />
        Output
      </button>
      {open && <EnvLogView id={outputId} runId={runId} processId={row.id} />}
    </article>
  );
}

/** Live console output of one managed process: polled every 2 s while mounted and the page is visible. */
function EnvLogView({ id, runId, processId }: { id: string; runId: string; processId: string }) {
  const [output, setOutput] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const preRef = useRef<HTMLPreElement>(null);
  const stickRef = useRef(true);

  useEffect(() => {
    let cancelled = false;
    let inFlight = false;
    const load = async () => {
      if (inFlight || (typeof document !== 'undefined' && document.hidden)) return;
      inFlight = true;
      try {
        const res = await reinforceApi.environmentLogs(runId, processId, ENVIRONMENT_LOG_TAIL);
        if (cancelled) return;
        const text = typeof res?.output === 'string' ? res.output : '';
        setOutput((prev) => (prev === text ? prev : text));
        setError(null);
      } catch (err) {
        if (!cancelled) setError(errorMessage(err));
      } finally {
        inFlight = false;
      }
    };
    void load();
    const timer = window.setInterval(() => void load(), ENV_LOG_POLL_MS);
    return () => {
      cancelled = true;
      window.clearInterval(timer);
    };
  }, [runId, processId]);

  useLayoutEffect(() => {
    const el = preRef.current;
    if (el && stickRef.current) el.scrollTop = el.scrollHeight;
  }, [output]);

  return (
    <div className="lc-rf-env-out" id={id}>
      {error && <p className="lc-rf-field-error">Couldn&apos;t read the output: {error}</p>}
      <pre
        ref={preRef}
        className={clsx('lc-rf-env-log', !output && 'is-empty')}
        role="log"
        aria-label="Process output"
        tabIndex={0}
        onScroll={() => {
          const el = preRef.current;
          if (el) stickRef.current = el.scrollHeight - el.scrollTop - el.clientHeight < 24;
        }}
      >
        {output === null ? 'Loading output…' : output || 'No output yet.'}
      </pre>
    </div>
  );
}

// ───────────────────────────── operator / builder sessions ─────────────────────────────

function SessionConsole({ sessionId, source }: { sessionId: string; source: 'operator' | 'builder' }) {
  const [view, setView] = useState<'terminals' | 'processes'>('terminals');
  const running = useApp((s) => s.runtime[sessionId]?.running === true);

  useEffect(() => {
    socket.send({ type: 'subscribe', sessionId });
  }, [sessionId]);

  return (
    <div className="lc-rf-sesscon">
      <div className="lc-rf-sesscon-head">
        <div className="lc-rf-kindtoggle" role="radiogroup" aria-label="Console view">
          {(['terminals', 'processes'] as const).map((v) => (
            <button
              key={v}
              type="button"
              role="radio"
              aria-checked={view === v}
              className={clsx('lc-rf-kindtoggle-btn', view === v && 'is-on')}
              onClick={() => setView(v)}
            >
              {v === 'terminals' ? 'Terminals' : 'Processes'}
            </button>
          ))}
        </div>
        {running ? (
          <span className="lc-rf-live-badge">
            <span className="lc-rf-dot is-running" aria-hidden="true" />
            {source === 'operator' ? 'Working' : 'Live'}
          </span>
        ) : (
          <span className="lc-rf-hud">Idle</span>
        )}
      </div>
      <div className="lc-rf-sesscon-body">
        {view === 'terminals' ? (
          <TerminalPanel key={sessionId} sessionId={sessionId} />
        ) : source === 'operator' ? (
          <OperatorProcesses sessionId={sessionId} />
        ) : (
          <BuilderProcesses sessionId={sessionId} />
        )}
      </div>
    </div>
  );
}

function OperatorProcesses({ sessionId }: { sessionId: string }) {
  const session = useOperatorSession((s) => s.sessions[sessionId]);
  useEffect(() => useOperatorSession.getState().retain(sessionId), [sessionId]);
  return <SessionProcesses session={session} />;
}

function BuilderProcesses({ sessionId }: { sessionId: string }) {
  const session = useReinforce((s) => s.transcripts[sessionId]);
  useEffect(() => useReinforce.getState().retainTranscript(sessionId), [sessionId]);
  return <SessionProcesses session={session} />;
}

function SessionProcesses({ session }: { session: Session | undefined }) {
  if (!session) {
    return (
      <div className="lc-rf-live-empty">
        <LoaderCircle size={16} className="lc-spin" aria-hidden="true" />
        <p>Loading session…</p>
      </div>
    );
  }
  return <ProcessesPanel session={session} />;
}
