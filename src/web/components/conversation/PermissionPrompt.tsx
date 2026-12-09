import { useCallback, useEffect, useRef, useState, type ComponentType } from 'react';
import { ExternalLink, FilePenLine, FileText, Play, ShieldQuestionMark, SquareTerminal } from 'lucide-react';
import type { PermissionDecision, PermissionRequest } from '../../../shared/protocol';
import { useApp } from '../../state/store';
import { DiffView, ToolDisplayView } from '../messages';
import { splitInlineCode } from './composerLogic';
import { afterPaint } from './useMenuNavigation';

type IconType = ComponentType<{ size?: number | string; className?: string; 'aria-hidden'?: boolean }>;

const TOOL_ICONS: Record<string, IconType> = {
  run_command: SquareTerminal,
  start_process: Play,
  write_file: FilePenLine,
  edit_file: FilePenLine,
  http_request: ExternalLink,
  read_file: FileText,
  list_directory: FileText,
  glob: FileText,
  grep: FileText,
};

const COMMAND_TOOLS = new Set(['run_command', 'start_process']);

export function InlineCodeText({ text }: { text: string }) {
  return (
    <>
      {splitInlineCode(text).map((seg, i) =>
        seg.code ? (
          <code key={i} className="lc-inline-code">
            {seg.text}
          </code>
        ) : (
          <span key={i}>{seg.text}</span>
        ),
      )}
    </>
  );
}

function isEditableTarget(el: EventTarget | null): el is HTMLElement {
  if (!(el instanceof HTMLElement)) return false;
  return el.isContentEditable || el.tagName === 'INPUT' || el.tagName === 'TEXTAREA' || el.tagName === 'SELECT';
}

function overlayOpen(): boolean {
  return !!document.querySelector('.lc-modal-backdrop, .lc-popover');
}

export interface PermissionPromptProps {
  request: PermissionRequest;
  /** Answer handler for a session other than the active one (e.g. a Reinforce builder session). Default: store. */
  onRespond?: (decision: PermissionDecision, feedback?: string) => void;
}

export function PermissionPrompt({ request, onRespond }: PermissionPromptProps) {
  const storeRespond = useApp((s) => s.respondPermission);
  const respondPermission = onRespond ?? storeRespond;
  const [feedback, setFeedback] = useState('');
  const [responded, setResponded] = useState(false);
  const respondedRef = useRef(false);
  const cardRef = useRef<HTMLDivElement>(null);
  const feedbackRef = useRef<HTMLInputElement>(null);

  // A new request (same component instance) resets the prompt.
  useEffect(() => {
    respondedRef.current = false;
    setResponded(false);
    setFeedback('');
    return afterPaint(() => {
      const card = cardRef.current;
      if (!card) return;
      // Don't steal focus from another text field the user is typing in.
      const active = document.activeElement;
      const typingElsewhere =
        active instanceof HTMLElement &&
        !card.contains(active) &&
        (active.isContentEditable || active.tagName === 'INPUT' || active.tagName === 'SELECT' ||
          (active.tagName === 'TEXTAREA' && active.offsetParent !== null));
      if (!typingElsewhere) card.focus({ preventScroll: true });
    });
  }, [request.requestId]);

  const decide = useCallback(
    (decision: PermissionDecision, withFeedback?: string) => {
      if (respondedRef.current) return;
      respondedRef.current = true;
      setResponded(true);
      const fb = decision === 'deny' ? withFeedback?.trim() : undefined;
      respondPermission(decision, fb ? fb : undefined);
    },
    [respondPermission],
  );

  const hasAlways = !!request.alwaysAllowLabel?.trim();

  useEffect(() => {
    // Window capture phase: runs before the global Esc-to-abort handler (window, bubble), which skips
    // events we preventDefault().
    const onKey = (e: KeyboardEvent) => {
      if (e.defaultPrevented || e.ctrlKey || e.metaKey || e.altKey || e.isComposing) return;
      if (overlayOpen()) return;
      const target = e.target;
      const inFeedback = target === feedbackRef.current;
      const inCard = target instanceof Node && !!cardRef.current?.contains(target);

      if (e.key === 'Escape') {
        if (inFeedback && feedbackRef.current?.value) {
          e.preventDefault();
          setFeedback('');
          return;
        }
        if (isEditableTarget(target) && !inCard) return; // someone else's input
        e.preventDefault();
        decide('deny');
        return;
      }

      if (inFeedback) {
        if (e.key === 'Enter' && !e.shiftKey) {
          e.preventDefault();
          const value = feedbackRef.current?.value.trim() ?? '';
          if (value) decide('deny', value);
        }
        return;
      }
      if (isEditableTarget(target)) return;

      if (e.key === '1') {
        e.preventDefault();
        decide('allow_once');
      } else if (e.key === '2' && hasAlways) {
        e.preventDefault();
        decide('allow_always');
      } else if (e.key === '3') {
        e.preventDefault();
        decide('deny', feedbackRef.current?.value);
      } else if (e.key === 'Enter' && !e.shiftKey) {
        // Enter on a focused button activates that button instead.
        if (target instanceof HTMLElement && target.closest('button, a, [role="button"]')) return;
        e.preventDefault();
        decide('allow_once');
      }
    };
    window.addEventListener('keydown', onKey, true);
    return () => window.removeEventListener('keydown', onKey, true);
  }, [decide, hasAlways]);

  const Icon = TOOL_ICONS[request.toolName] ?? ShieldQuestionMark;
  const isCommand = COMMAND_TOOLS.has(request.toolName);
  const preview = request.preview;
  const titleId = `lc-perm-title-${request.requestId}`;

  return (
    <div
      ref={cardRef}
      className="lc-prompt lc-permission-prompt"
      role="alertdialog"
      aria-labelledby={titleId}
      tabIndex={-1}
      data-responded={responded || undefined}
    >
      <div className="lc-prompt-header">
        <span className="lc-prompt-icon" aria-hidden>
          <Icon size={16} />
        </span>
        <span id={titleId} className="lc-prompt-title">
          {request.title}
        </span>
        <span className="lc-badge lc-prompt-tool">{request.toolName}</span>
      </div>

      {request.description &&
        (isCommand ? (
          <pre className="lc-prompt-command" title={request.description}>
            <span className="lc-prompt-command-prompt" aria-hidden>
              ${' '}
            </span>
            {request.description}
          </pre>
        ) : (
          <div className="lc-prompt-path" title={request.description}>
            {request.description}
          </div>
        ))}

      {preview && (
        <div className="lc-prompt-preview">
          {preview.kind === 'diff' ? (
            <DiffView diff={preview.diff} path={preview.path} maxHeight={320} />
          ) : (
            <ToolDisplayView display={preview} content="" />
          )}
        </div>
      )}

      <div className="lc-prompt-options" role="group" aria-label="Decision">
        <button
          type="button"
          className="lc-prompt-option"
          data-kind="allow"
          disabled={responded}
          onClick={() => decide('allow_once')}
        >
          <span className="lc-kbd">1</span>
          <span className="lc-prompt-option-label">Allow once</span>
        </button>
        {hasAlways && (
          <button
            type="button"
            className="lc-prompt-option"
            data-kind="always"
            disabled={responded}
            onClick={() => decide('allow_always')}
          >
            <span className="lc-kbd">2</span>
            <span className="lc-prompt-option-label">
              <InlineCodeText text={request.alwaysAllowLabel} />
            </span>
          </button>
        )}
        <div className="lc-prompt-deny-row">
          <button
            type="button"
            className="lc-prompt-option"
            data-kind="deny"
            disabled={responded}
            onClick={() => decide('deny', feedback)}
          >
            <span className="lc-kbd">3</span>
            <span className="lc-prompt-option-label">{feedback.trim() ? 'Deny with feedback' : 'Deny'}</span>
          </button>
          <input
            ref={feedbackRef}
            className="lc-input lc-prompt-feedback"
            value={feedback}
            onChange={(e) => setFeedback(e.target.value)}
            placeholder="Tell Somnus what to do instead"
            aria-label="Tell Somnus what to do instead"
            disabled={responded}
            spellCheck
          />
        </div>
      </div>
      <div className="lc-prompt-hint">
        <span className="lc-kbd">Enter</span> allow once · <span className="lc-kbd">Esc</span> deny
      </div>
    </div>
  );
}
