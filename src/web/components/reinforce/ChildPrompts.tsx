import { useEffect } from 'react';
import { socket } from '../../api/ws';
import { useApp } from '../../state/store';
import { useReinforce } from '../../state/reinforceStore';
import { PermissionPrompt } from '../conversation/PermissionPrompt';
import { QuestionPrompt } from '../conversation/QuestionPrompt';

/**
 * Pending permission request / question of a builder session or of the run operator (non-YOLO runs), answered inline
 * from the run view. The runtime state comes from the main store, which records `session_state` for every session.
 */
export function ChildPrompts({
  sessionId,
  label,
  role = 'builder',
}: {
  sessionId: string;
  label: string;
  role?: 'builder' | 'operator';
}) {
  const permission = useApp((s) => s.runtime[sessionId]?.pendingPermission ?? null);
  const question = useApp((s) => s.runtime[sessionId]?.pendingQuestion ?? null);
  const who = role === 'operator' ? 'operator' : 'builder';

  // Ask for a session_state snapshot so a request that is already pending (e.g. after a reload) shows up.
  useEffect(() => {
    socket.send({ type: 'subscribe', sessionId });
  }, [sessionId]);

  if (!permission && !question) return null;

  return (
    <section className="lc-rf-approval" aria-label={permission ? 'Approval needed' : `The ${who} has a question`}>
      <div className="lc-rf-approval-head">
        <span className="lc-rf-eyebrow is-warning">{permission ? 'Approval needed' : `Question from the ${who}`}</span>
        <span className="lc-rf-hud">{label}</span>
      </div>
      <p className="lc-rf-approval-note">
        {permission
          ? role === 'operator'
            ? 'The operator is waiting for your decision before it continues. YOLO mode auto-approves its actions.'
            : 'The builder is waiting for your decision. YOLO mode auto-approves these requests in future runs.'
          : `The ${who} asked a question and is waiting for your answer.`}
      </p>
      {permission ? (
        <PermissionPrompt
          key={permission.requestId}
          request={permission}
          onRespond={(decision, feedback) => useReinforce.getState().respondPermission(permission, decision, feedback)}
        />
      ) : question ? (
        <QuestionPrompt
          key={question.requestId}
          request={question}
          onRespond={(answer) => useReinforce.getState().respondQuestion(question, answer)}
        />
      ) : null}
    </section>
  );
}
