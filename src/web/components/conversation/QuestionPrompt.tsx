import { useCallback, useEffect, useRef, useState } from 'react';
import { ArrowUp, MessageCircleQuestionMark } from 'lucide-react';
import type { QuestionRequest } from '../../../shared/protocol';
import { useApp } from '../../state/store';
import { Markdown } from '../messages';
import { afterPaint } from './useMenuNavigation';

function isEditableTarget(el: EventTarget | null): boolean {
  if (!(el instanceof HTMLElement)) return false;
  return el.isContentEditable || el.tagName === 'INPUT' || el.tagName === 'TEXTAREA' || el.tagName === 'SELECT';
}

export interface QuestionPromptProps {
  request: QuestionRequest;
  /** Answer handler for a session other than the active one (e.g. a Reinforce builder session). Default: store. */
  onRespond?: (answer: string) => void;
}

export function QuestionPrompt({ request, onRespond }: QuestionPromptProps) {
  const storeRespond = useApp((s) => s.respondQuestion);
  const respondQuestion = onRespond ?? storeRespond;
  const [answer, setAnswer] = useState('');
  const [sent, setSent] = useState(false);
  const sentRef = useRef(false);
  const cardRef = useRef<HTMLDivElement>(null);
  const inputRef = useRef<HTMLInputElement>(null);
  const options = request.options ?? [];
  const hasOptions = options.length > 0;

  useEffect(() => {
    sentRef.current = false;
    setSent(false);
    setAnswer('');
    return afterPaint(() => {
      if (hasOptions) cardRef.current?.focus({ preventScroll: true });
      else inputRef.current?.focus({ preventScroll: true });
    });
  }, [request.requestId, hasOptions]);

  const submit = useCallback(
    (value: string) => {
      const v = value.trim();
      if (!v || sentRef.current) return;
      sentRef.current = true;
      setSent(true);
      respondQuestion(v);
    },
    [respondQuestion],
  );

  useEffect(() => {
    if (!hasOptions) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.defaultPrevented || e.ctrlKey || e.metaKey || e.altKey || e.isComposing) return;
      if (document.querySelector('.lc-modal-backdrop, .lc-popover')) return;
      if (isEditableTarget(e.target)) return;
      const n = Number(e.key);
      if (Number.isInteger(n) && n >= 1 && n <= Math.min(9, options.length)) {
        e.preventDefault();
        submit(options[n - 1]);
      }
    };
    window.addEventListener('keydown', onKey, true);
    return () => window.removeEventListener('keydown', onKey, true);
  }, [hasOptions, options, submit]);

  return (
    <div
      ref={cardRef}
      className="lc-prompt lc-question-prompt"
      role="dialog"
      aria-label="Somnus has a question"
      tabIndex={-1}
      data-responded={sent || undefined}
    >
      <div className="lc-prompt-header">
        <span className="lc-prompt-icon" aria-hidden>
          <MessageCircleQuestionMark size={16} />
        </span>
        <span className="lc-prompt-title">Somnus has a question</span>
      </div>
      <div className="lc-question-text">
        <Markdown content={request.question} />
      </div>
      {hasOptions && (
        <div className="lc-prompt-options" role="group" aria-label="Answers">
          {options.map((opt, i) => (
            <button
              key={`${i}:${opt}`}
              type="button"
              className="lc-prompt-option"
              data-kind="option"
              disabled={sent}
              onClick={() => submit(opt)}
            >
              {i < 9 && <span className="lc-kbd">{i + 1}</span>}
              <span className="lc-prompt-option-label">{opt}</span>
            </button>
          ))}
        </div>
      )}
      <form
        className="lc-question-answer"
        onSubmit={(e) => {
          e.preventDefault();
          submit(answer);
        }}
      >
        <input
          ref={inputRef}
          className="lc-input"
          value={answer}
          onChange={(e) => setAnswer(e.target.value)}
          placeholder={hasOptions ? 'Or type a different answer…' : 'Type your answer…'}
          aria-label="Your answer"
          disabled={sent}
        />
        <button
          type="submit"
          className="lc-send-btn"
          disabled={sent || !answer.trim()}
          title="Send answer (Enter)"
          aria-label="Send answer"
        >
          <ArrowUp size={16} strokeWidth={2.4} aria-hidden />
        </button>
      </form>
      {hasOptions && (
        <div className="lc-prompt-hint">
          Press <span className="lc-kbd">1</span>–<span className="lc-kbd">{Math.min(9, options.length)}</span> to pick
          an answer
        </div>
      )}
    </div>
  );
}
