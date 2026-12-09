import { useEffect, useRef, useState, type ReactNode } from 'react';
import { clsx } from 'clsx';
import { CircleCheck, CircleSlash, CircleX, Copy, ExternalLink, LoaderCircle, Play, RotateCcw, SquareTerminal } from 'lucide-react';
import type { ReinforceRun } from '../../../../shared/protocol';
import type { ProjectRunResult } from '../../../../shared/reinforce';
import { errorMessage } from '../../../lib/format';
import { useReinforce } from '../../../state/reinforceStore';
import { useApp } from '../../../state/store';
import { Popover } from '../../common/Popover';
import { currentPlan, isWebUrl, resultHeadline, resultTone, runButtonState } from './runProjectLogic';

/** `npm start` style spans of a plain sentence → <code>. */
function withCode(text: string): ReactNode[] {
  return text.split(/`([^`\n]+)`/g).map((part, i) => (i % 2 === 1 ? <code key={i}>{part}</code> : part));
}

function openExternal(url: string): void {
  const desktop = typeof window !== 'undefined' ? window.localClaudeDesktop : undefined;
  if (desktop) void desktop.openExternal(url).catch(() => window.open(url, '_blank', 'noopener,noreferrer'));
  else window.open(url, '_blank', 'noopener,noreferrer');
}

async function copy(text: string): Promise<void> {
  try {
    await navigator.clipboard.writeText(text);
    useApp.getState().addToast('success', 'Copied.');
  } catch (err) {
    useApp.getState().addToast('error', `Couldn't copy: ${errorMessage(err)}`);
  }
}

function ResultView({ result }: { result: ProjectRunResult }) {
  const tone = resultTone(result);
  const Icon = tone === 'success' ? CircleCheck : tone === 'danger' ? CircleX : CircleSlash;
  return (
    <>
      <div className={clsx('lc-rf-runproj-head', `is-${tone}`)}>
        <Icon size={15} aria-hidden="true" />
        <span>{resultHeadline(result)}</span>
      </div>
      <p className="lc-rf-runproj-detail">{withCode(result.detail)}</p>
      {result.url &&
        (isWebUrl(result.url) ? (
          <a
            className="lc-rf-runproj-url"
            href={result.url}
            target="_blank"
            rel="noreferrer"
            onClick={(e) => {
              e.preventDefault();
              openExternal(result.url!);
            }}
            title="Open in the browser"
          >
            <ExternalLink size={13} aria-hidden="true" />
            <span>{result.url}</span>
          </a>
        ) : (
          <div className="lc-rf-runproj-url is-file">
            <span title={result.url}>{result.url}</span>
            <button type="button" className="lc-rf-icon-btn" onClick={() => void copy(result.url!)} title="Copy the address" aria-label="Copy the address">
              <Copy size={13} aria-hidden="true" />
            </button>
          </div>
        ))}
      {result.output && (
        <pre className="lc-rf-runproj-output">
          <code>{result.output}</code>
        </pre>
      )}
    </>
  );
}

/**
 * RUN ▶ in the run chat's top bar (SPEC-PHASE3.md §20): runs the project in the run's folder — a server in the
 * background (CONSOLES → App), a program once — and shows the outcome in a popover. Disabled while a GOAL run builds /
 * evaluates; the tooltip shows how the project is run (the detected plan).
 */
export function RunProjectButton({ run }: { run: ReinforceRun }) {
  const state = useReinforce((s) => s.projectRuns[run.id]);
  const loaded = useReinforce((s) => s.runPlans[run.id]);
  const plan = currentPlan(run, loaded);
  const busy = !!state?.busy;
  const button = runButtonState(run, plan, busy);
  const [open, setOpen] = useState(false);
  const anchorRef = useRef<HTMLButtonElement>(null);
  const store = useReinforce.getState;
  const workspace = run.config.workspace;
  const hasPlan = !!run.runPlan;

  // runs loaded from disk carry no plan until the server detects one: ask once per folder
  useEffect(() => {
    if (!workspace || hasPlan) return;
    void store().loadRunPlan(run.id);
  }, [run.id, workspace, hasPlan, store]);

  if (!button.visible) return null;

  const start = () => {
    setOpen(true);
    void store().runProject(run.id);
  };
  const result = state?.result ?? null;

  return (
    <>
      <button
        ref={anchorRef}
        type="button"
        className={clsx('lc-rf-btn lc-rf-runproj-btn', busy && 'is-busy')}
        disabled={button.disabled && !busy}
        aria-disabled={button.disabled || undefined}
        onClick={() => (busy ? setOpen(true) : button.disabled ? undefined : start())}
        title={button.title}
      >
        {busy ? <LoaderCircle size={13} className="lc-spin" aria-hidden="true" /> : <Play size={12} aria-hidden="true" />}
        Run
      </button>
      <Popover open={open} onClose={() => setOpen(false)} anchorRef={anchorRef} placement="bottom-end" className="lc-rf-runproj">
        <div className="lc-rf-runproj-body" role="dialog" aria-label="Run the project">
          {busy ? (
            <div className="lc-rf-runproj-head">
              <LoaderCircle size={15} className="lc-spin" aria-hidden="true" />
              <span>Starting the project…</span>
            </div>
          ) : state?.error ? (
            <>
              <div className="lc-rf-runproj-head is-danger">
                <CircleX size={15} aria-hidden="true" />
                <span>Could not run the project</span>
              </div>
              <p className="lc-rf-runproj-detail">{state.error}</p>
            </>
          ) : result ? (
            <ResultView result={result} />
          ) : (
            <p className="lc-rf-runproj-detail">{plan ? withCode(plan.summary) : 'Run the project in its folder.'}</p>
          )}
          {plan && (busy || result) && <p className="lc-rf-runproj-plan">How to run: {withCode(plan.summary)}</p>}
          <div className="lc-rf-runproj-actions">
            {result?.processId && (
              <button
                type="button"
                className="lc-rf-btn lc-rf-btn-sm lc-rf-btn-ghost"
                onClick={() => {
                  setOpen(false);
                  store().openPanel('consoles');
                }}
              >
                <SquareTerminal size={13} aria-hidden="true" />
                Console
              </button>
            )}
            <button type="button" className="lc-rf-btn lc-rf-btn-sm" disabled={busy || button.disabled} title={button.disabled ? button.title : undefined} onClick={start}>
              <RotateCcw size={12} aria-hidden="true" />
              {result || state?.error ? 'Run again' : 'Run'}
            </button>
          </div>
        </div>
      </Popover>
    </>
  );
}
