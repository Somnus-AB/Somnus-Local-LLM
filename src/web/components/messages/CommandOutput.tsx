import { memo, useLayoutEffect, useMemo, useRef, useState, type ReactNode } from 'react';
import { LoaderCircle } from 'lucide-react';
import { clsx } from 'clsx';
import { formatDuration } from '../../lib/format';
import { CopyButton } from './CopyButton';
import { limitLines } from './textUtils';

export interface CommandOutputProps {
  command: string;
  output: string;
  exitCode: number | null;
  running: boolean;
  timedOut?: boolean;
  durationMs?: number | null;
  cwd?: string;
  /** Max height of the output area in px (default 320) */
  maxHeight?: number;
  /** Replaces the default exit-code footer content */
  footer?: ReactNode;
}

const RUNNING_TAIL_LINES = 300;
const DONE_TAIL_LINES = 500;

export const CommandOutput = memo(function CommandOutput({
  command,
  output,
  exitCode,
  running,
  timedOut = false,
  durationMs = null,
  cwd,
  maxHeight = 320,
  footer,
}: CommandOutputProps) {
  const [showAll, setShowAll] = useState(false);
  const preRef = useRef<HTMLPreElement>(null);
  const stickRef = useRef(true);

  const limited = useMemo(
    () => limitLines(output, showAll ? Number.MAX_SAFE_INTEGER : running ? RUNNING_TAIL_LINES : DONE_TAIL_LINES, 'tail'),
    [output, showAll, running],
  );

  // Output ends are what matter: start scrolled to the bottom and follow new output unless the user scrolled up.
  useLayoutEffect(() => {
    const el = preRef.current;
    if (el && stickRef.current) el.scrollTop = el.scrollHeight;
  }, [limited.text]);

  const onScroll = () => {
    const el = preRef.current;
    if (!el) return;
    stickRef.current = el.scrollHeight - el.scrollTop - el.clientHeight < 24;
  };

  let status: ReactNode;
  if (footer !== undefined) status = footer;
  else if (running)
    status = (
      <span className="lc-term-status">
        <LoaderCircle size={12} className="lc-msg-spin" aria-hidden="true" /> Running
      </span>
    );
  else if (timedOut) status = <span className="lc-exit tone-warning">timed out</span>;
  else if (exitCode !== null)
    status = <span className={clsx('lc-exit', exitCode === 0 ? 'tone-success' : 'tone-danger')}>exit {exitCode}</span>;
  else status = null;

  return (
    <div className="lc-term">
      <div className="lc-term-cmd" title={cwd ? `in ${cwd}` : undefined}>
        <span className="lc-term-prompt" aria-hidden="true">
          $
        </span>
        <span className="lc-term-cmdtext">{command}</span>
        <CopyButton text={command} label="Copy command" size={13} />
      </div>
      {limited.hiddenLines > 0 && (
        <button type="button" className="lc-show-all is-top" onClick={() => setShowAll(true)}>
          {limited.hiddenLines} earlier {limited.hiddenLines === 1 ? 'line' : 'lines'} hidden · Show all
        </button>
      )}
      <pre ref={preRef} className="lc-term-out" style={{ maxHeight }} onScroll={onScroll}>
        {limited.text ? (
          limited.text
        ) : (
          <span className="lc-term-empty">{running ? 'Waiting for output…' : '(no output)'}</span>
        )}
      </pre>
      {(status || durationMs != null) && (
        <div className="lc-term-foot">
          {status}
          <span className="lc-term-spacer" />
          {durationMs != null && !running && <span className="lc-term-duration">{formatDuration(durationMs)}</span>}
        </div>
      )}
    </div>
  );
});
