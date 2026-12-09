import { memo, useMemo, useState } from 'react';
import { AppWindow, Circle, CircleCheck, CircleDot, Image as ImageIcon, SquareTerminal } from 'lucide-react';
import { clsx } from 'clsx';
import type { ImageDescription, ImageRef, TodoItem, ToolDisplay, ToolResultMessage } from '../../../shared/protocol';
import { shortUrl, terminalTabKey } from '../../state/devtoolsLogic';
import { useDevtools } from '../../state/devtoolsStore';
import { useApp } from '../../state/store';
import { CommandOutput } from './CommandOutput';
import { DiffView } from './DiffView';
import { ImageDescriptions, ImageThumbnails } from './ImageLightbox';
import { limitLines } from './textUtils';
import { browserHeadline, terminalHeadline } from './toolSummary';

// ───────── long text (virtualized by truncation) ─────────

export interface LongTextProps {
  text: string;
  /** Which end to keep when the text is long */
  from?: 'head' | 'tail';
  maxLines?: number;
  tone?: 'error' | 'muted';
  emptyText?: string;
  maxHeight?: number;
}

export function LongText({
  text,
  from = 'head',
  maxLines = 400,
  tone,
  emptyText = '(no output)',
  maxHeight = 320,
}: LongTextProps) {
  const [all, setAll] = useState(false);
  const limited = useMemo(
    () => limitLines(text, all ? Number.MAX_SAFE_INTEGER : maxLines, from),
    [text, all, maxLines, from],
  );
  const more =
    limited.hiddenLines > 0 ? (
      <button type="button" className={clsx('lc-show-all', from === 'tail' && 'is-top')} onClick={() => setAll(true)}>
        {from === 'tail' ? `Show ${limited.hiddenLines} earlier lines` : `Show ${limited.hiddenLines} more lines`}
      </button>
    ) : null;
  return (
    <div className={clsx('lc-longtext', tone && `is-${tone}`)}>
      {from === 'tail' && more}
      <pre className="lc-longtext-pre" style={{ maxHeight }}>
        {limited.text.trim() ? limited.text : <span className="lc-longtext-empty">{emptyText}</span>}
      </pre>
      {from === 'head' && more}
    </div>
  );
}

// ───────── read_file view ─────────

const READ_LINE_RE = /^\s*(\d+)\t(.*)$/;
const READ_PREVIEW_LINES = 30;

function ReadView({ content }: { content: string }) {
  const [all, setAll] = useState(false);
  const parsed = useMemo(() => {
    const rows: { n: number; text: string }[] = [];
    const notes: string[] = [];
    for (const line of content.split('\n')) {
      const m = READ_LINE_RE.exec(line);
      if (m) rows.push({ n: Number(m[1]), text: m[2].replace(/\r$/, '') });
      else if (line.trim()) notes.push(line.trim());
    }
    return { rows, notes };
  }, [content]);

  if (parsed.rows.length === 0) {
    return <LongText text={content} emptyText="(file is empty)" tone="muted" />;
  }
  const shown = all ? parsed.rows : parsed.rows.slice(0, READ_PREVIEW_LINES);
  const hidden = parsed.rows.length - shown.length;
  return (
    <div className="lc-read">
      <div className="lc-read-scroll">
        <table className="lc-read-table">
          <tbody>
            {shown.map((r, i) => (
              <tr key={i}>
                <td className="lc-read-num">{r.n}</td>
                <td className="lc-read-code">{r.text || ' '}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {hidden > 0 && (
        <button type="button" className="lc-show-all" onClick={() => setAll(true)}>
          Show all {parsed.rows.length} lines
        </button>
      )}
      {parsed.notes.length > 0 && <div className="lc-read-note">{parsed.notes.join(' ')}</div>}
    </div>
  );
}

// ───────── todos / question ─────────

export function TodoChecklist({ todos }: { todos: readonly TodoItem[] }) {
  if (todos.length === 0) return <div className="lc-longtext-empty lc-todos-empty">No tasks</div>;
  return (
    <ul className="lc-todos">
      {todos.map((t, i) => {
        const Icon = t.status === 'completed' ? CircleCheck : t.status === 'in_progress' ? CircleDot : Circle;
        return (
          <li key={t.id || i} className={clsx('lc-todo', `is-${t.status}`)}>
            <Icon size={15} aria-hidden="true" />
            <span>{t.content}</span>
          </li>
        );
      })}
    </ul>
  );
}

function QuestionView({ question, answer }: { question: string; answer: string }) {
  return (
    <dl className="lc-qa">
      <dt>Q</dt>
      <dd>{question}</dd>
      <dt>A</dt>
      <dd className={clsx(!answer && 'lc-qa-empty')}>{answer || 'No answer'}</dd>
    </dl>
  );
}

// ───────── devtools displays (image / terminal / browser) ─────────

const NO_IMAGES: readonly ImageRef[] = [];

/** The right panel exists for the Code conversation on screen, so panel links only make sense there. */
export function panelLinkAvailable(s: { section: string; activeSessionId: string | null }, sessionId: string): boolean {
  return s.section === 'code' && s.activeSessionId === sessionId;
}

/** "Show terminal →" / "Show browser →": opens the right panel tab for the conversation that is on screen. */
function OpenPanelButton({
  sessionId,
  tab,
  terminalId,
}: {
  sessionId: string;
  tab: 'terminal' | 'browser';
  terminalId?: string;
}) {
  const available = useApp((s) => panelLinkAvailable(s, sessionId));
  if (!available) return null;
  const label = tab === 'terminal' ? 'Show terminal' : 'Show browser';
  return (
    <button
      type="button"
      className="lc-dt-card-link"
      onClick={() => {
        if (terminalId) useDevtools.getState().selectTerminalTab(sessionId, terminalTabKey('terminal', terminalId));
        useApp.getState().setRightPanel(tab);
      }}
      title={tab === 'terminal' ? 'Open this terminal in the Terminal panel' : "Open the agent's browser in the Browser panel"}
    >
      {label}
      <span aria-hidden="true">→</span>
    </button>
  );
}

function ImageResultView({
  display,
  content,
  status,
  images,
  descriptions,
}: {
  display: Extract<ToolDisplay, { kind: 'image' }>;
  content: string;
  status?: ToolResultMessage['status'];
  images: readonly ImageRef[];
  descriptions: readonly ImageDescription[] | undefined;
}) {
  const refs = display.images && display.images.length > 0 ? display.images : images;
  const failed = status === 'error';
  return (
    <div className="lc-dt-card" data-kind="image">
      {display.caption && (
        <div className="lc-dt-card-head">
          <ImageIcon size={13} aria-hidden="true" className="lc-dt-card-icon" />
          <span className="lc-dt-card-title">
            <span className="lc-dt-card-context" title={display.caption}>
              {display.caption}
            </span>
          </span>
        </div>
      )}
      {refs.length > 0 ? (
        <>
          <ImageThumbnails images={refs} descriptions={descriptions} />
          <ImageDescriptions images={refs} descriptions={descriptions} />
        </>
      ) : null}
      {(failed || refs.length === 0) && (
        <LongText text={content} tone={failed ? 'error' : status === 'ok' ? undefined : 'muted'} maxLines={80} />
      )}
    </div>
  );
}

function TerminalResultView({
  display,
  content,
  status,
  sessionId,
}: {
  display: Extract<ToolDisplay, { kind: 'terminal' }>;
  content: string;
  status?: ToolResultMessage['status'];
  sessionId: string | null;
}) {
  const head = terminalHeadline(display);
  const screen = typeof display.screen === 'string' ? display.screen : '';
  const failed = status === 'error';
  return (
    <div className="lc-dt-card" data-kind="terminal">
      <div className="lc-dt-card-head">
        <SquareTerminal size={13} aria-hidden="true" className="lc-dt-card-icon" />
        <span className="lc-dt-card-title">
          <span className="lc-dt-card-verb">{head.verb}</span>
          {head.code && (
            <code className="lc-dt-card-code" title={head.code}>
              {head.code}
            </code>
          )}
          {head.context && <span className="lc-dt-card-context">{head.context}</span>}
        </span>
        {display.terminalId && (
          <span className="lc-dt-card-chip" title="Terminal id">
            {display.terminalId}
          </span>
        )}
        {sessionId && display.terminalId && (
          <OpenPanelButton sessionId={sessionId} tab="terminal" terminalId={display.terminalId} />
        )}
      </div>
      {failed ? (
        <LongText text={content} tone="error" maxLines={60} />
      ) : screen.trim() ? (
        <div className="lc-dt-card-screen">
          <LongText text={screen} from="tail" maxLines={40} maxHeight={300} />
        </div>
      ) : (
        <LongText text={content} tone={status === 'ok' ? undefined : 'muted'} emptyText="(empty screen)" maxLines={60} />
      )}
    </div>
  );
}

function BrowserResultView({
  display,
  content,
  status,
  images,
  descriptions,
  sessionId,
}: {
  display: Extract<ToolDisplay, { kind: 'browser' }>;
  content: string;
  status?: ToolResultMessage['status'];
  images: readonly ImageRef[];
  descriptions: readonly ImageDescription[] | undefined;
  sessionId: string | null;
}) {
  const shots = display.screenshot ? [display.screenshot] : images;
  const failed = status === 'error';
  const summary = display.summary?.trim() ?? '';
  const errors = display.consoleErrors > 0 ? display.consoleErrors : 0;
  return (
    <div className="lc-dt-card" data-kind="browser">
      <div className="lc-dt-card-head">
        <AppWindow size={13} aria-hidden="true" className="lc-dt-card-icon" />
        <span className="lc-dt-card-title">
          <span className="lc-dt-card-verb">{browserHeadline(display)}</span>
          {display.url && (
            <code className="lc-dt-card-code" title={display.url}>
              {shortUrl(display.url, 70)}
            </code>
          )}
        </span>
        {errors > 0 && (
          <span className="lc-tool-badge tone-danger" title="Console errors on the page">
            {errors} console error{errors === 1 ? '' : 's'}
          </span>
        )}
        {sessionId && <OpenPanelButton sessionId={sessionId} tab="browser" />}
      </div>
      {display.title && (
        <div className="lc-dt-card-sub" title={display.title}>
          {display.title}
        </div>
      )}
      {summary && summary !== content.trim() && <div className="lc-dt-card-summary">{summary}</div>}
      {shots.length > 0 && (
        <>
          <ImageThumbnails images={shots} descriptions={descriptions} />
          <ImageDescriptions images={shots} descriptions={descriptions} />
        </>
      )}
      {content.trim() !== '' &&
        (failed ? (
          <LongText text={content} tone="error" maxLines={60} />
        ) : (
          <details className="lc-dt-card-details">
            <summary>What the agent read</summary>
            <LongText text={content} maxLines={120} maxHeight={280} tone={status === 'ok' ? undefined : 'muted'} />
          </details>
        ))}
    </div>
  );
}

// ───────── dispatcher ─────────

export interface ToolDisplayViewProps {
  display: ToolDisplay | null;
  /** The tool result text the model saw */
  content: string;
  /** Result status; `error` tints plain-text fallbacks */
  status?: ToolResultMessage['status'];
  /** Omit the diff path header (when the surrounding row already shows the path) */
  compact?: boolean;
  /** Images stored for the result (ToolResultMessage.images) — used when the display carries no refs */
  images?: readonly ImageRef[];
  /** Vision-model descriptions of the images (ToolResultMessage.imageDescriptions) */
  imageDescriptions?: readonly ImageDescription[];
  /** Session of the message; enables "Show terminal / browser" links for the conversation on screen */
  sessionId?: string | null;
}

export const ToolDisplayView = memo(function ToolDisplayView({
  display,
  content,
  status,
  compact = false,
  images,
  imageDescriptions,
  sessionId = null,
}: ToolDisplayViewProps) {
  const tone = status === 'error' ? 'error' : status === 'denied' || status === 'aborted' ? 'muted' : undefined;
  if (!display) return <LongText text={content} tone={tone} />;

  switch (display.kind) {
    case 'diff':
      return <DiffView diff={display.diff} path={compact ? undefined : display.path} />;
    case 'command':
      return (
        <CommandOutput
          command={display.command}
          output={display.output}
          exitCode={display.exitCode}
          running={false}
          timedOut={display.timedOut}
          durationMs={display.durationMs}
          cwd={display.cwd}
        />
      );
    case 'process': {
      const failed = display.status === 'exited' && display.exitCode !== null && display.exitCode !== 0;
      const label =
        display.status === 'running'
          ? 'running'
          : display.status === 'killed'
            ? 'stopped'
            : display.exitCode !== null
              ? `exited ${display.exitCode}`
              : 'exited';
      return (
        <CommandOutput
          command={display.command}
          output={display.output}
          exitCode={display.exitCode}
          running={false}
          footer={
            <span className="lc-term-status">
              <span className={clsx('lc-exit', display.status === 'running' ? 'tone-success' : failed ? 'tone-danger' : 'tone-muted')}>
                {label}
              </span>
              <span className="lc-term-procname">
                {display.name && display.name !== display.command ? `${display.name} · ` : ''}
                {display.processId}
              </span>
            </span>
          }
        />
      );
    }
    case 'read':
      return status === 'ok' || status === undefined ? <ReadView content={content} /> : <LongText text={content} tone={tone} />;
    case 'list':
    case 'search':
    case 'http':
      return <LongText text={content} tone={tone} />;
    case 'text':
      return <LongText text={display.text || content} tone={tone} />;
    case 'todos':
      return <TodoChecklist todos={display.todos} />;
    case 'question':
      return <QuestionView question={display.question} answer={display.answer} />;
    case 'image':
      return (
        <ImageResultView
          display={display}
          content={content}
          status={status}
          images={images ?? NO_IMAGES}
          descriptions={imageDescriptions}
        />
      );
    case 'terminal':
      return <TerminalResultView display={display} content={content} status={status} sessionId={sessionId} />;
    case 'browser':
      return (
        <BrowserResultView
          display={display}
          content={content}
          status={status}
          images={images ?? NO_IMAGES}
          descriptions={imageDescriptions}
          sessionId={sessionId}
        />
      );
    default:
      return <LongText text={content} tone={tone} />;
  }
});
