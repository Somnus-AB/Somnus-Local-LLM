import type { TodoItem } from '../../shared/protocol';
import type { ToolDefinition, ToolResult } from './types';
import { argString, oneLine } from './shell';

type Args = Record<string, unknown>;

const STATUS_ALIASES: Record<string, TodoItem['status']> = {
  pending: 'pending',
  todo: 'pending',
  not_started: 'pending',
  open: 'pending',
  queued: 'pending',
  in_progress: 'in_progress',
  inprogress: 'in_progress',
  active: 'in_progress',
  doing: 'in_progress',
  started: 'in_progress',
  working: 'in_progress',
  completed: 'completed',
  complete: 'completed',
  done: 'completed',
  finished: 'completed',
};

function normalizeStatus(raw: unknown): TodoItem['status'] | null {
  if (raw === undefined || raw === null || raw === '') return 'pending';
  if (typeof raw === 'boolean') return raw ? 'completed' : 'pending';
  const key = String(raw)
    .trim()
    .toLowerCase()
    .replace(/[\s-]+/g, '_');
  return STATUS_ALIASES[key] ?? null;
}

function checkbox(status: TodoItem['status']): string {
  return status === 'completed' ? '[x]' : status === 'in_progress' ? '[~]' : '[ ]';
}

export const todoWriteTool: ToolDefinition<Args> = {
  name: 'todo_write',
  description:
    'Create or update your task list for multi-step work. Always send the COMPLETE list — it replaces the previous one. ' +
    'Keep exactly one task "in_progress" while you work on it and mark tasks "completed" as soon as they are done. ' +
    'Example: {"todos": [{"content": "Add the login route", "status": "completed"}, {"content": "Write tests", "status": "in_progress"}, {"content": "Run the test suite", "status": "pending"}]}.',
  parameters: {
    type: 'object',
    properties: {
      todos: {
        type: 'array',
        description: 'The full task list, in order.',
        items: {
          type: 'object',
          properties: {
            content: { type: 'string', description: 'Short imperative description of the task.' },
            status: { type: 'string', enum: ['pending', 'in_progress', 'completed'], description: 'Task status.' },
          },
          required: ['content', 'status'],
        },
      },
    },
    required: ['todos'],
  },
  permission: 'read',
  allowedInPlanMode: true,
  describe: () => 'Update todos',
  async execute(args, ctx): Promise<ToolResult> {
    let raw: unknown = args.todos;
    if (typeof raw === 'string') {
      try {
        raw = JSON.parse(raw);
      } catch {
        return {
          content: 'Error: "todos" must be an array like [{"content": "Write tests", "status": "pending"}].',
          isError: true,
        };
      }
    }
    if (raw && typeof raw === 'object' && !Array.isArray(raw) && Array.isArray((raw as { todos?: unknown }).todos)) {
      raw = (raw as { todos: unknown[] }).todos;
    }
    if (!Array.isArray(raw)) {
      return {
        content: 'Error: "todos" must be an array like [{"content": "Write tests", "status": "pending"}].',
        isError: true,
      };
    }

    const todos: TodoItem[] = [];
    const problems: string[] = [];
    raw.forEach((item, index) => {
      let content = '';
      let statusRaw: unknown = 'pending';
      if (typeof item === 'string') content = item;
      else if (item && typeof item === 'object') {
        const obj = item as Record<string, unknown>;
        content = argString(obj.content ?? obj.task ?? obj.title ?? obj.text ?? obj.description) ?? '';
        statusRaw = obj.status ?? obj.state ?? (obj.done === true ? 'completed' : undefined);
      }
      content = content.trim();
      const status = normalizeStatus(statusRaw);
      if (!content) problems.push(`item ${index + 1} has no content`);
      if (!status) problems.push(`item ${index + 1} has invalid status "${String(statusRaw)}" (use pending, in_progress or completed)`);
      if (content && status) todos.push({ id: `t${index + 1}`, content, status });
    });
    if (problems.length) return { content: `Error: invalid todos — ${problems.join('; ')}.`, isError: true };

    ctx.setTodos(todos);

    const done = todos.filter((t) => t.status === 'completed').length;
    const active = todos.filter((t) => t.status === 'in_progress').length;
    let reminder: string;
    if (todos.length === 0) reminder = 'The todo list is now empty.';
    else if (done === todos.length) reminder = 'All tasks are completed.';
    else if (active === 1) reminder = 'Keep exactly one task in_progress and mark it completed as soon as it is done.';
    else if (active === 0) reminder = 'Reminder: mark the task you are working on now as in_progress (exactly one at a time).';
    else reminder = `Reminder: ${active} tasks are in_progress — keep exactly one in_progress at a time.`;

    const checklist = todos.map((t) => `${checkbox(t.status)} ${t.content}`).join('\n');
    return {
      content: `Todo list updated (${done}/${todos.length} completed):\n${checklist}${checklist ? '\n\n' : ''}${reminder}`,
      display: { kind: 'todos', todos },
    };
  },
};

function parseOptions(raw: unknown): string[] {
  let list: unknown[] = [];
  if (Array.isArray(raw)) list = raw;
  else if (typeof raw === 'string' && raw.trim()) {
    try {
      const parsed = JSON.parse(raw);
      list = Array.isArray(parsed) ? parsed : [raw];
    } catch {
      list = raw.split(/\r?\n|\|/);
    }
  }
  const options = list
    .map((o) => {
      if (typeof o === 'string') return o;
      if (o && typeof o === 'object') {
        const obj = o as Record<string, unknown>;
        return argString(obj.label ?? obj.text ?? obj.value ?? obj.option) ?? '';
      }
      return argString(o) ?? '';
    })
    .map((s) => s.trim())
    .filter(Boolean);
  return [...new Set(options)].slice(0, 10);
}

export const askUserTool: ToolDefinition<Args> = {
  name: 'ask_user',
  description:
    'Ask the user a question and wait for the answer. Use it only when you need a decision or information you cannot find yourself ' +
    '(ambiguous requirements, choosing between approaches). Offer short options when there are clear choices.',
  parameters: {
    type: 'object',
    properties: {
      question: { type: 'string', description: 'The question, clear and specific.' },
      options: {
        type: 'array',
        items: { type: 'string' },
        description: 'Optional short answer choices, e.g. ["Use PostgreSQL", "Use SQLite"]. The user can still type their own answer.',
      },
    },
    required: ['question'],
  },
  permission: 'interactive',
  allowedInPlanMode: true,
  describe: (args) => `Ask: ${oneLine(args?.question ?? '', 80)}`,
  async execute(args, ctx): Promise<ToolResult> {
    const question = (argString(args.question) ?? '').trim();
    if (!question) return { content: 'Error: "question" is required.', isError: true };
    const options = parseOptions(args.options);
    const answer = String((await ctx.askUser(question, options)) ?? '').trim();
    return {
      content: answer ? `User answered: ${answer}` : 'User answered with an empty response.',
      display: { kind: 'question', question, answer },
    };
  },
};
