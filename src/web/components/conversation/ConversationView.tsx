import { useRef, useState, type DragEvent } from 'react';
import { ImagePlus } from 'lucide-react';
import { selectActiveRuntime, selectActiveSession, useApp } from '../../state/store';
import { MessageList } from '../messages';
import { Composer, type ComposerHandle } from './Composer';
import { EmptyState } from './EmptyState';
import { PermissionPrompt } from './PermissionPrompt';
import { QuestionPrompt } from './QuestionPrompt';
import { QueuedMessages } from './QueuedMessages';
import { draftKeyFor } from './composerLogic';

function hasFiles(e: DragEvent): boolean {
  const types = e.dataTransfer?.types;
  if (!types) return false;
  for (let i = 0; i < types.length; i++) if (types[i] === 'Files') return true;
  return false;
}

export default function ConversationView() {
  const session = useApp(selectActiveSession);
  const storeMode = useApp((s) => s.mode);
  const runtime = useApp(selectActiveRuntime);
  const mode = session?.mode ?? storeMode;
  const composerRef = useRef<ComposerHandle>(null);
  const dragDepth = useRef(0);
  const [dragging, setDragging] = useState(false);

  const running = !!runtime?.running;
  const showEmpty = !session || (session.messages.length === 0 && !running);
  const pendingPermission = runtime?.pendingPermission ?? null;
  const pendingQuestion = runtime?.pendingQuestion ?? null;
  const draftKey = draftKeyFor(session?.id ?? null, mode);

  const onDragEnter = (e: DragEvent<HTMLDivElement>) => {
    if (!hasFiles(e)) return;
    e.preventDefault();
    dragDepth.current++;
    setDragging(true);
  };
  const onDragOver = (e: DragEvent<HTMLDivElement>) => {
    if (!hasFiles(e)) return;
    e.preventDefault();
    e.dataTransfer.dropEffect = 'copy';
  };
  const onDragLeave = (e: DragEvent<HTMLDivElement>) => {
    if (!hasFiles(e)) return;
    dragDepth.current = Math.max(0, dragDepth.current - 1);
    if (dragDepth.current === 0) setDragging(false);
  };
  const onDrop = (e: DragEvent<HTMLDivElement>) => {
    if (!hasFiles(e)) return;
    e.preventDefault();
    dragDepth.current = 0;
    setDragging(false);
    const files = Array.from(e.dataTransfer.files ?? []);
    if (files.length) composerRef.current?.addFiles(files);
  };

  return (
    <div
      className="lc-conversation"
      data-mode={mode}
      onDragEnter={onDragEnter}
      onDragOver={onDragOver}
      onDragLeave={onDragLeave}
      onDrop={onDrop}
    >
      {showEmpty || !session ? (
        <EmptyState session={session} mode={mode} composerRef={composerRef} />
      ) : (
        <>
          <MessageList session={session} />
          <div className="lc-dock">
            <div className="lc-dock-inner">
              <QueuedMessages sessionId={session.id} />
              {pendingPermission ? (
                <PermissionPrompt key={pendingPermission.requestId} request={pendingPermission} />
              ) : pendingQuestion ? (
                <QuestionPrompt key={pendingQuestion.requestId} request={pendingQuestion} />
              ) : null}
              <Composer
                key={draftKey}
                session={session}
                mode={mode}
                variant="dock"
                hidden={!!(pendingPermission || pendingQuestion)}
                handleRef={composerRef}
              />
            </div>
          </div>
        </>
      )}
      {dragging && (
        <div className="lc-drop-overlay" aria-hidden>
          <div className="lc-drop-overlay-card">
            <ImagePlus size={22} />
            Drop images to attach
          </div>
        </div>
      )}
    </div>
  );
}
