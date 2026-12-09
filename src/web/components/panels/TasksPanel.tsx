import { Circle, CircleCheck, CircleDot, ListTodo } from 'lucide-react';
import type { Session, TodoItem } from '../../../shared/protocol';

const EMPTY_TODOS: TodoItem[] = [];

const STATUS_LABEL: Record<TodoItem['status'], string> = {
  pending: 'Pending',
  in_progress: 'In progress',
  completed: 'Completed',
};

export function TasksPanel({ session }: { session: Session | null }) {
  const todos = session?.todos ?? EMPTY_TODOS;

  if (todos.length === 0) {
    return (
      <div className="lc-rp-empty">
        <ListTodo size={26} aria-hidden className="lc-rp-empty-icon" />
        <div className="lc-rp-empty-title">No tasks yet</div>
        <div className="lc-rp-empty-text">
          {session?.mode === 'chat'
            ? 'Task lists are created by the coding agent in Code sessions.'
            : 'For multi-step work the agent writes a task list here and keeps it updated as it goes.'}
        </div>
      </div>
    );
  }

  const done = todos.filter((t) => t.status === 'completed').length;
  const current = todos.find((t) => t.status === 'in_progress');
  const pct = Math.round((done / todos.length) * 100);

  return (
    <div className="lc-tasks">
      <div className="lc-tasks-summary">
        <div className="lc-tasks-summary-row">
          <span className="lc-tasks-count">
            {done} of {todos.length} done
          </span>
          <span className="lc-tasks-pct">{pct}%</span>
        </div>
        <div className="lc-tasks-progress" role="progressbar" aria-valuemin={0} aria-valuemax={todos.length} aria-valuenow={done}>
          <div className="lc-tasks-progress-bar" style={{ width: `${pct}%` }} />
        </div>
        {current && (
          <div className="lc-tasks-current" title={current.content}>
            Now: {current.content}
          </div>
        )}
      </div>
      <ul className="lc-tasks-list">
        {todos.map((t) => (
          <li key={t.id} className="lc-task" data-status={t.status} title={`${STATUS_LABEL[t.status]}: ${t.content}`}>
            <span className="lc-task-icon" aria-label={STATUS_LABEL[t.status]}>
              {t.status === 'completed' ? (
                <CircleCheck size={16} aria-hidden />
              ) : t.status === 'in_progress' ? (
                <CircleDot size={16} aria-hidden />
              ) : (
                <Circle size={16} aria-hidden />
              )}
            </span>
            <span className="lc-task-text">{t.content}</span>
          </li>
        ))}
      </ul>
    </div>
  );
}
