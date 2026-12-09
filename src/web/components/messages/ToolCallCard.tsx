import { memo, useMemo, useState, type ReactNode } from 'react';
import {
  Activity,
  AppWindow,
  Camera,
  ChevronRight,
  CircleStop,
  FilePen,
  FilePenLine,
  FilePlus,
  FileText,
  FolderSearch,
  FolderTree,
  Globe,
  Hand,
  Image as ImageIcon,
  ListTodo,
  LoaderCircle,
  MessageCircleQuestionMark,
  Monitor,
  Play,
  Plug,
  ScrollText,
  SquareTerminal,
  Terminal,
  TextSearch,
  Wrench,
  type LucideIcon,
} from 'lucide-react';
import { createTwoFilesPatch } from 'diff';
import { clsx } from 'clsx';
import type { ToolCall, ToolResultMessage } from '../../../shared/protocol';
import { useApp } from '../../state/store';
import { formatDuration } from '../../lib/format';
import { CommandOutput } from './CommandOutput';
import { DiffView } from './DiffView';
import { ImageThumbnails } from './ImageLightbox';
import { LongText, ToolDisplayView } from './ToolDisplayView';
import { limitLines } from './textUtils';
import { summarizeTool, toolResultImages, type ToolIconKey, type ToolPhase } from './toolSummary';

const ICONS: Record<ToolIconKey, LucideIcon> = {
  read: FileText,
  write: FilePen,
  create: FilePlus,
  edit: FilePenLine,
  list: FolderTree,
  glob: FolderSearch,
  grep: TextSearch,
  command: Terminal,
  process: Play,
  processOutput: ScrollText,
  processStop: CircleStop,
  processes: Activity,
  http: Globe,
  todos: ListTodo,
  question: MessageCircleQuestionMark,
  terminal: SquareTerminal,
  browser: AppWindow,
  image: ImageIcon,
  screenshot: Camera,
  screen: Monitor,
  mcp: Plug,
  unknown: Wrench,
};

const LIVE_TAIL_LINES = 5;

export interface ToolCallCardProps {
  call: ToolCall;
  /** The matching tool result, if it exists yet */
  result: ToolResultMessage | null | undefined;
  /** This call is the one currently executing in an active run */
  live: boolean;
  sessionId: string;
  /** A later call of the same batch waiting for `live` to finish */
  queued?: boolean;
}

function str(v: unknown): string | null {
  return typeof v === 'string' ? v : null;
}

function withNewline(s: string): string {
  return s.endsWith('\n') ? s : s + '\n';
}

/** Body for calls without a result: what the model asked to do. */
function ArgsView({ call }: { call: ToolCall }) {
  const args = call.arguments ?? {};
  const path = str(args.path) ?? 'file';
  const editPatch = useMemo(() => {
    if (call.name !== 'edit_file') return null;
    const oldS = str(args.old_string);
    const newS = str(args.new_string);
    if (oldS === null || newS === null) return null;
    try {
      return createTwoFilesPatch(path, path, withNewline(oldS), withNewline(newS));
    } catch {
      return null;
    }
  }, [call.name, args.old_string, args.new_string, path]);

  if (editPatch) return <DiffView diff={editPatch} />;
  if (call.name === 'write_file' && typeof args.content === 'string') {
    return <LongText text={args.content} emptyText="(empty file)" maxLines={200} />;
  }
  const shellLike =
    ((call.name === 'run_command' || call.name === 'start_process') && typeof args.command === 'string') ||
    (call.name === 'terminal' && typeof args.command === 'string' && args.command.trim() !== '');
  if (shellLike) {
    return (
      <div className="lc-term">
        <div className="lc-term-cmd">
          <span className="lc-term-prompt" aria-hidden="true">
            $
          </span>
          <span className="lc-term-cmdtext">{String(args.command)}</span>
        </div>
      </div>
    );
  }
  let json: string;
  try {
    json = JSON.stringify(args, null, 2);
  } catch {
    json = String(args);
  }
  return <LongText text={json === '{}' ? '' : json} emptyText="(no arguments)" />;
}

export const ToolCallCard = memo(function ToolCallCard({ call, result, live, sessionId, queued = false }: ToolCallCardProps) {
  const pending = !result && live;
  const liveOutput = useApp((s) => (pending ? s.liveToolOutput[call.id] : undefined));
  const awaitingApproval = useApp((s) => pending && s.runtime[sessionId]?.pendingPermission?.toolCallId === call.id);
  const awaitingAnswer = useApp((s) => pending && s.runtime[sessionId]?.pendingQuestion?.toolCallId === call.id);
  const workspace = useApp((s) => s.sessionsById[sessionId]?.workspace ?? null);

  const phase: ToolPhase = result
    ? 'done'
    : live
      ? awaitingApproval
        ? 'awaiting_approval'
        : awaitingAnswer
          ? 'awaiting_answer'
          : 'running'
      : queued
        ? 'queued'
        : 'interrupted';

  const summary = useMemo(() => summarizeTool(call, result ?? null, phase, workspace), [call, result, phase, workspace]);
  const [expandedOverride, setExpanded] = useState<boolean | null>(null);
  const expanded = expandedOverride ?? result?.status === 'error';
  const previewImages = useMemo(() => (result && result.status === 'ok' ? toolResultImages(result) : []), [result]);

  const stateClass =
    phase === 'done'
      ? `is-${result!.status}`
      : phase === 'awaiting_approval' || phase === 'awaiting_answer'
        ? 'is-awaiting'
        : `is-${phase}`;

  const Icon = phase === 'awaiting_approval' ? Hand : ICONS[summary.icon];
  const title = [summary.verb, summary.target].filter(Boolean).join(' ');
  const commandArg = str(call.arguments?.command);
  const liveTail = useMemo(
    () => (!expanded && liveOutput ? limitLines(liveOutput, LIVE_TAIL_LINES, 'tail').text : ''),
    [expanded, liveOutput],
  );

  let body: ReactNode = null;
  if (expanded) {
    if (result) {
      body = (
        <ToolDisplayView
          display={result.display}
          content={result.content}
          status={result.status}
          images={result.images}
          imageDescriptions={result.imageDescriptions}
          sessionId={sessionId}
          compact
        />
      );
    } else if (liveOutput) {
      body = commandArg ? (
        <CommandOutput command={commandArg} output={liveOutput} exitCode={null} running={phase === 'running'} />
      ) : (
        <LongText text={liveOutput} from="tail" />
      );
    } else {
      body = <ArgsView call={call} />;
    }
  }

  return (
    <div className={clsx('lc-tool', stateClass, expanded && 'is-expanded')}>
      <button
        type="button"
        className="lc-tool-row"
        onClick={() => setExpanded(!expanded)}
        aria-expanded={expanded}
        title={title}
      >
        <span className="lc-tool-icon" aria-hidden="true">
          {phase === 'running' ? <LoaderCircle size={15} className="lc-msg-spin" /> : <Icon size={15} />}
        </span>
        <span className="lc-tool-verb">{summary.verb}</span>
        {summary.target && (
          <span className={clsx('lc-tool-target', summary.targetStyle === 'code' && 'is-code')}>{summary.target}</span>
        )}
        {summary.diffStat && (
          <span className="lc-tool-diffstat">
            <span className="lc-add">+{summary.diffStat.added}</span>
            <span className="lc-del">−{summary.diffStat.removed}</span>
          </span>
        )}
        {summary.meta && <span className="lc-tool-meta">· {summary.meta}</span>}
        {summary.badge && <span className={clsx('lc-tool-badge', `tone-${summary.badge.tone}`)}>{summary.badge.text}</span>}
        <span className="lc-tool-spacer" />
        {summary.durationMs != null && phase === 'done' && (
          <span className="lc-tool-duration">{formatDuration(summary.durationMs)}</span>
        )}
        <ChevronRight size={14} className="lc-tool-chevron" aria-hidden="true" />
      </button>
      {liveTail && (
        <pre className="lc-tool-live" aria-live="off">
          {liveTail}
        </pre>
      )}
      {!expanded && previewImages.length > 0 && (
        <div className="lc-tool-images">
          <ImageThumbnails images={previewImages} descriptions={result?.imageDescriptions} size="sm" />
        </div>
      )}
      {body && <div className="lc-tool-body">{body}</div>}
    </div>
  );
});
