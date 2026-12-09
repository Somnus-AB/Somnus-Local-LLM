import fs from 'node:fs';
import path from 'node:path';
import type { DataCollector } from '../../src/shared/collector';
import type {
  CreateDatasetRequest,
  DatasetInfo,
  DatasetSource,
  HfDatasetHit,
  PermissionMode,
  ServerEvent,
  Session,
} from '../../src/shared/protocol';
import type { RunInput, RunOutcome } from '../../src/server/agent/types';
import { defaultSettings } from '../../src/server/config';
import type { OllamaChatRequest } from '../../src/server/ollama/types';
import type { CollectorDeps, CollectorOptions } from '../../src/server/training/collector';
import { exampleHash, normalizeExample, type TrainingExample } from '../../src/server/training/datasets';
import { createFakeOllama, lastUserText, modelInfo, schemaKeys, waitFor, type FakeOllama } from './training-fakes';

/** Fakes for the data collector tests (no network, Ollama or real agent needed; collectors run as real processes). */

export { makeTempDir, removeDir, waitFor } from './training-fakes';

// ───────────────────────────── datasets ─────────────────────────────

export function createFakeDatasets() {
  const infos = new Map<string, DatasetInfo>();
  const rows = new Map<string, TrainingExample[]>();
  let counter = 0;
  return {
    infos,
    rows,
    get(id: string): DatasetInfo | undefined {
      const info = infos.get(id);
      return info ? structuredClone(info) : undefined;
    },
    async create(req: CreateDatasetRequest): Promise<DatasetInfo> {
      counter++;
      const now = Date.now();
      const info: DatasetInfo = {
        id: `ds_${counter.toString(16).padStart(12, '0')}`,
        name: req.name,
        description: req.description ?? '',
        kind: req.kind,
        createdAt: now,
        updatedAt: now,
        examples: 0,
        tokensEstimate: 0,
        sources: [],
        building: false,
        buildProgress: null,
        buildDetail: null,
        error: null,
      };
      infos.set(info.id, info);
      rows.set(info.id, []);
      return structuredClone(info);
    },
    async appendExamples(id: string, examples: TrainingExample[], source: DatasetSource): Promise<DatasetInfo> {
      const info = infos.get(id);
      if (!info) throw new Error('Dataset not found.');
      const list = rows.get(id)!;
      const seen = new Set(list.map(exampleHash));
      for (const value of examples) {
        const res = normalizeExample(value, info.kind);
        if (!res.ok) continue;
        const hash = exampleHash(res.example);
        if (seen.has(hash)) continue;
        seen.add(hash);
        list.push(res.example);
      }
      info.examples = list.length;
      if (!info.sources.some((s) => JSON.stringify(s) === JSON.stringify(source))) info.sources.push(structuredClone(source));
      return structuredClone(info);
    },
    async exampleHashes(id: string): Promise<Set<string>> {
      return new Set((rows.get(id) ?? []).map(exampleHash));
    },
  };
}

export type FakeDatasets = ReturnType<typeof createFakeDatasets>;

// ───────────────────────────── teacher ─────────────────────────────

export const DEFAULT_PLAN = {
  summary: 'Collect Swedish news headlines from a public feed.',
  sources: [
    { kind: 'rss', target: 'https://example.com/feed.xml', why: 'Public news feed with new headlines every day.', estimatedItems: 30 },
    { kind: 'website', target: 'https://example.org/private-forum', why: 'A discussion forum.', estimatedItems: null },
  ],
  exampleFormat: 'headline + article text → the user asks for a summary, the assistant answers with it',
  risks: ['Respect the feed terms.'],
};

export interface TeacherOptions {
  plan?: unknown;
  keywords?: string[];
  /** return this for plan calls (e.g. invalid JSON) */
  planReply?: string;
  syntheticPrompts?: string[];
}

function between(text: string, start: string, end: string): string {
  const i = text.indexOf(start);
  if (i < 0) return '';
  const j = text.indexOf(end, i + start.length);
  return text.slice(i + start.length, j < 0 ? undefined : j).trim();
}

/** Answers keyword, plan, conversion and synthetic calls deterministically. */
export function teacherHandler(opts: TeacherOptions = {}) {
  return (req: OllamaChatRequest): string => {
    const keys = schemaKeys(req);
    const user = lastUserText(req);
    if (keys.includes('keywords')) return JSON.stringify({ keywords: opts.keywords ?? ['swedish news', 'headlines'] });
    if (keys.includes('sources')) return opts.planReply ?? JSON.stringify(opts.plan ?? DEFAULT_PLAN);
    if (keys.includes('pairs')) {
      const title = /^Title: (.*)$/m.exec(user)?.[1]?.trim() ?? 'item';
      const body = between(user, '<<<', '>>>');
      return JSON.stringify({
        pairs: [
          { question: `What happened: ${title}?`, answer: `${title}. ${body}` },
          { question: `Summarise the news about ${title}.`, answer: `In short: ${body}` },
        ],
        skip: null,
      });
    }
    if (keys.includes('prompts')) {
      return JSON.stringify({ prompts: opts.syntheticPrompts ?? ['Explain how to read a news headline critically.', 'What makes a good news summary?', 'How do newspapers verify sources?'] });
    }
    return `A careful expert answer to: ${user.slice(0, 80)}`;
  };
}

export function createTeacher(opts: TeacherOptions = {}): FakeOllama {
  return createFakeOllama(teacherHandler(opts), [modelInfo('teacher'), modelInfo('builder')]);
}

// ───────────────────────────── collector programs ─────────────────────────────

/** A Node collector following the contract; behaviour switches via flag files in its folder. */
export const NODE_COLLECTOR = String.raw`import fs from 'node:fs';
import crypto from 'node:crypto';
const args = process.argv.slice(2);
const i = args.indexOf('--max-items');
const max = i >= 0 ? Number(args[i + 1]) : 100;
const dry = args.includes('--dry-run');
const out = (o) => process.stdout.write(JSON.stringify(o) + '\n');
fs.writeFileSync(dry ? 'pid-dry.txt' : 'pid.txt', String(process.pid));
if (fs.existsSync('fail.flag')) { process.stderr.write('boom: the collector crashed\n'); process.exit(3); }
const data = fs.existsSync('source-data.json') ? JSON.parse(fs.readFileSync('source-data.json', 'utf8')) : [];
const ignoreState = fs.existsSync('ignore-state.flag');
const state = !ignoreState && fs.existsSync('state.json') ? JSON.parse(fs.readFileSync('state.json', 'utf8')) : { seen: [] };
const seen = new Set(state.seen);
out({ type: 'log', message: 'starting' + (dry ? ' (dry run)' : '') });
let count = 0;
const lines = [];
for (const d of data) {
  if (count >= max) break;
  const id = crypto.createHash('sha256').update(d.url + '\n' + d.text).digest('hex');
  if (seen.has(id)) continue;
  seen.add(id);
  count++;
  lines.push(JSON.stringify({ id, source: 's1', url: d.url, title: d.title, text: d.text, license: 'CC-BY-4.0', fetchedAt: new Date().toISOString() }));
  out({ type: 'progress', items: count, source: 's1' });
}
if (!dry && fs.existsSync('slow.flag')) { out({ type: 'log', message: 'waiting' }); await new Promise((r) => setTimeout(r, 60000)); }
if (!dry) {
  fs.mkdirSync('raw', { recursive: true });
  if (lines.length) fs.appendFileSync('raw/items.jsonl', lines.join('\n') + '\n');
  if (!ignoreState) fs.writeFileSync('state.json', JSON.stringify({ seen: [...seen] }));
}
if (count === 0) out({ type: 'progress', items: 0, source: 's1' });
`;

export const BROKEN_NODE_COLLECTOR = `process.stderr.write('SyntaxError: something is wrong\\n');\nprocess.exit(2);\n`;

export const PYTHON_COLLECTOR = `import hashlib, json, os, sys
args = sys.argv[1:]
max_items = int(args[args.index('--max-items') + 1]) if '--max-items' in args else 100
dry = '--dry-run' in args
def out(o):
    sys.stdout.write(json.dumps(o) + '\\n')
    sys.stdout.flush()
data = json.load(open('source-data.json', encoding='utf-8')) if os.path.exists('source-data.json') else []
state = json.load(open('state.json', encoding='utf-8')) if os.path.exists('state.json') else {'seen': []}
seen = set(state['seen'])
lines = []
count = 0
for d in data:
    if count >= max_items:
        break
    item_id = hashlib.sha256((d['url'] + '\\n' + d['text']).encode('utf-8')).hexdigest()
    if item_id in seen:
        continue
    seen.add(item_id)
    count += 1
    lines.append(json.dumps({'id': item_id, 'source': 's1', 'url': d['url'], 'title': d['title'], 'text': d['text'], 'license': 'CC0-1.0', 'fetchedAt': '2026-01-01T00:00:00Z'}))
    out({'type': 'progress', 'items': count, 'source': 's1'})
out({'type': 'progress', 'items': count, 'source': 's1'})
if not dry:
    os.makedirs('raw', exist_ok=True)
    if lines:
        with open(os.path.join('raw', 'items.jsonl'), 'a', encoding='utf-8', newline='\\n') as f:
            f.write('\\n'.join(lines) + '\\n')
    with open('state.json', 'w', encoding='utf-8') as f:
        json.dump({'seen': sorted(seen)}, f)
`;

export interface SourceRow {
  url: string;
  title: string;
  text: string;
}

export function writeSourceData(folder: string, rows: SourceRow[]): void {
  fs.mkdirSync(folder, { recursive: true });
  fs.writeFileSync(path.join(folder, 'source-data.json'), JSON.stringify(rows));
}

// ───────────────────────────── runs & sessions ─────────────────────────────

export interface RunCall {
  sessionId: string;
  text: string;
  opts: { maxAgentTurns?: number; permissionMode?: PermissionMode } | undefined;
}

export type RunHandler = (call: RunCall, ctx: { session: Session; index: number; waitForAbort(): Promise<RunOutcome> }) => Promise<RunOutcome> | RunOutcome;

export function createFakeRuns(sessions: Map<string, Session>, handler: RunHandler) {
  const calls: RunCall[] = [];
  const aborted: string[] = [];
  const forced: string[] = [];
  const abortWaiters = new Map<string, () => void>();
  const runs = {
    calls,
    aborted,
    forced,
    handler,
    async runAndWait(sessionId: string, input: RunInput, opts?: RunCall['opts']): Promise<RunOutcome> {
      const session = sessions.get(sessionId);
      if (!session) throw new Error('Session not found. It may have been deleted.');
      const call = { sessionId, text: input.text, opts };
      calls.push(call);
      return runs.handler(call, {
        session,
        index: calls.length - 1,
        waitForAbort: () => new Promise<RunOutcome>((resolve) => abortWaiters.set(sessionId, () => resolve({ reason: 'aborted' }))),
      });
    },
    abort(sessionId: string): boolean {
      aborted.push(sessionId);
      const wake = abortWaiters.get(sessionId);
      abortWaiters.delete(sessionId);
      wake?.();
      return !!wake;
    },
    forceStop(sessionId: string): boolean {
      forced.push(sessionId);
      const wake = abortWaiters.get(sessionId);
      abortWaiters.delete(sessionId);
      wake?.();
      return !!wake;
    },
  };
  return runs;
}

export type FakeRuns = ReturnType<typeof createFakeRuns>;

/** Runs that write `program` as the collector entrypoint into the session folder. */
export function writesProgram(file: string, program: string | ((index: number) => string)): RunHandler {
  return (_call, { session, index }) => {
    fs.writeFileSync(path.join(session.workspace!, file), typeof program === 'function' ? program(index) : program);
    return { reason: 'completed' };
  };
}

export interface Harness {
  deps: CollectorDeps;
  events: ServerEvent[];
  datasets: FakeDatasets;
  sessions: Map<string, Session>;
  runs: FakeRuns;
  ollama: FakeOllama;
  searches: string[];
  updates(id: string): DataCollector[];
}

export function createHarness(o: {
  dataDir: string;
  handler: RunHandler;
  ollama?: FakeOllama;
  datasets?: FakeDatasets;
  hits?: HfDatasetHit[];
  options?: CollectorOptions;
}): Harness {
  const events: ServerEvent[] = [];
  const sessions = new Map<string, Session>();
  const datasets = o.datasets ?? createFakeDatasets();
  const ollama = o.ollama ?? createTeacher();
  const runs = createFakeRuns(sessions, o.handler);
  const searches: string[] = [];
  const deps: CollectorDeps = {
    getOllama: () => ollama,
    getSettings: () => ({ ...defaultSettings(), shell: 'powershell' }),
    broadcast: (event) => events.push(event),
    dataDir: () => o.dataDir,
    runs,
    createChildSession: (opts) => {
      const now = Date.now();
      const session: Session = {
        id: `sess_${sessions.size + 1}`,
        mode: 'code',
        title: opts.title,
        createdAt: now,
        updatedAt: now,
        workspace: opts.workspace,
        settings: { model: opts.model, effort: 'off', contextWindow: 32768, temperature: null, permissionMode: 'bypass' },
        messages: [],
        todos: [],
        allowRules: [],
        lastUsage: null,
        origin: { kind: 'collector', collectorId: opts.collectorId, datasetId: opts.datasetId },
      };
      sessions.set(session.id, session);
      return session;
    },
    datasets,
    hfSearchDatasets: async (query) => {
      searches.push(query);
      return o.hits ?? [{ id: 'news/swedish-headlines', downloads: 1200, likes: 10, description: 'Swedish headlines', gated: false }];
    },
    options: {
      node: () => ({ file: process.execPath, args: [], env: {}, description: 'Node (test)' }),
      python: async () => null,
      uv: async () => null,
      eventThrottleMs: 10,
      stopGraceMs: 3000,
      ...o.options,
    },
  };
  return {
    deps,
    events,
    datasets,
    sessions,
    runs,
    ollama,
    searches,
    updates: (id) => events.flatMap((e) => (e.type === 'collector_updated' && e.collector.id === id ? [e.collector] : [])),
  };
}

export async function waitForCollector(
  get: () => DataCollector | undefined,
  predicate: (c: DataCollector) => boolean,
  what: string,
  timeoutMs = 20_000,
): Promise<DataCollector> {
  await waitFor(() => {
    const c = get();
    return !!c && predicate(c);
  }, timeoutMs, what);
  return get()!;
}

export function isProcessAlive(pid: number): boolean {
  try {
    process.kill(pid, 0);
    return true;
  } catch (err) {
    return (err as NodeJS.ErrnoException).code === 'EPERM';
  }
}
