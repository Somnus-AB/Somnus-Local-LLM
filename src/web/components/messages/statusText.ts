import type { RunStatus } from '../../../shared/protocol';

/** Text + formatting for the StatusLine (pure, unit-tested). */

const GERUNDS: Record<string, string> = {
  run: 'Running',
  read: 'Reading',
  write: 'Writing',
  edit: 'Editing',
  create: 'Creating',
  update: 'Updating',
  list: 'Listing',
  search: 'Searching',
  grep: 'Searching',
  find: 'Finding',
  glob: 'Finding',
  start: 'Starting',
  stop: 'Stopping',
  kill: 'Stopping',
  fetch: 'Fetching',
  request: 'Requesting',
  ask: 'Asking',
  check: 'Checking',
  get: 'Getting',
  send: 'Sending',
  delete: 'Deleting',
  open: 'Opening',
  wait: 'Waiting',
  execute: 'Executing',
  install: 'Installing',
  build: 'Building',
  test: 'Testing',
};

const HTTP_METHODS = new Set(['GET', 'POST', 'PUT', 'PATCH', 'DELETE', 'HEAD', 'OPTIONS']);

/** "Run npm test" → "Running npm test"; "GET http://x" → "Sending GET http://x"; other text → "Running <text>". */
export function describeToolActivity(detail: string): string {
  const d = detail.trim().replace(/(\.\.\.|…|\.)$/, '');
  if (!d) return 'Running tool';
  const space = d.indexOf(' ');
  const first = space === -1 ? d : d.slice(0, space);
  const rest = space === -1 ? '' : d.slice(space);
  if (HTTP_METHODS.has(first)) return `Sending ${d}`;
  const g = GERUNDS[first.toLowerCase()];
  if (g) return g + rest;
  if (/^[A-Z][a-z]+ing$/.test(first)) return d;
  return `Running ${d}`;
}

export const LOADING_MODEL_AFTER_MS = 3000;

export function statusText(status: RunStatus, detail: string | null, msInStatus: number): string {
  switch (status) {
    case 'waiting_model':
      return msInStatus >= LOADING_MODEL_AFTER_MS ? 'Loading model…' : 'Waiting for model…';
    case 'thinking':
      return 'Thinking…';
    case 'generating':
      return 'Writing…';
    case 'running_tool':
      return detail ? `${describeToolActivity(detail)}…` : 'Running tool…';
    case 'waiting_permission':
      return 'Waiting for your approval';
    case 'waiting_answer':
      return 'Waiting for your answer';
    case 'compacting':
      return 'Compacting conversation…';
    case 'analyzing_image': {
      // detail is e.g. "with qwen3-vl:latest" (or just the model name)
      const d = detail?.trim();
      if (!d) return 'Looking at the image…';
      return `Looking at the image ${/^with\s/i.test(d) ? d : `with ${d}`}…`;
    }
    case 'idle':
    default:
      return 'Working…';
  }
}

/** Elapsed-time label: "0s", "42s", "2m 05s", "1h 03m". */
export function formatElapsed(ms: number): string {
  const total = Math.max(0, Math.floor(ms / 1000));
  if (total < 60) return `${total}s`;
  const m = Math.floor(total / 60);
  const s = total % 60;
  if (m < 60) return `${m}m ${String(s).padStart(2, '0')}s`;
  const h = Math.floor(m / 60);
  return `${h}h ${String(m % 60).padStart(2, '0')}m`;
}
