import type {
  CollectorPlan,
  CollectorPlanSource,
  CollectorRun,
  CollectorSourceKind,
  CollectorStatus,
  CreateCollectorRequest,
  DataCollector,
} from '../../../../shared/collector';
import type { DatasetInfo, DatasetKind, DatasetSource } from '../../../../shared/training';
import type { StatusTone } from '../trainLogic';

/**
 * Pure helpers for data collectors in the Train section (SPEC-PHASE3.md §10.2): status wording and tones, the
 * "describe the data you want" composer draft, plan review, run history, schedule and example-source filters.
 * No React, no I/O — unit tested in tests/web/collector-logic.test.ts.
 */

// ───────────────────────────── validation ─────────────────────────────

const STATUSES: readonly CollectorStatus[] = [
  'planning',
  'awaiting_approval',
  'building',
  'running',
  'converting',
  'idle',
  'failed',
  'stopped',
];

export function isCollectorStatus(v: unknown): v is CollectorStatus {
  return typeof v === 'string' && (STATUSES as readonly string[]).includes(v);
}

/** Shape check for collectors arriving over REST / WebSocket. */
export function isDataCollector(v: unknown): v is DataCollector {
  const c = v as DataCollector | null;
  return (
    !!c &&
    typeof c === 'object' &&
    typeof c.id === 'string' &&
    typeof c.datasetId === 'string' &&
    isCollectorStatus(c.status) &&
    Array.isArray(c.runs) &&
    !!c.schedule &&
    typeof c.schedule === 'object' &&
    typeof c.createdAt === 'number' &&
    typeof c.updatedAt === 'number'
  );
}

// ───────────────────────────── status ─────────────────────────────

/** planning / building / running / converting: the collector is doing work right now. */
export function isCollectorActive(status: CollectorStatus): boolean {
  return status === 'planning' || status === 'building' || status === 'running' || status === 'converting';
}

export const COLLECTOR_STATUS_LABELS: Record<CollectorStatus, string> = {
  planning: 'Planning',
  awaiting_approval: 'Review plan',
  building: 'Building',
  running: 'Collecting',
  converting: 'Converting',
  idle: 'Ready',
  failed: 'Failed',
  stopped: 'Stopped',
};

/** Short status word; an idle collector with a schedule keeps "collecting" in the background. */
export function collectorStatusLabel(c: Pick<DataCollector, 'status' | 'schedule'>): string {
  if (c.status === 'idle' && c.schedule.everyHours !== null) return 'Collecting';
  if (c.status === 'running') return 'Collecting now';
  return COLLECTOR_STATUS_LABELS[c.status];
}

export function collectorTone(c: Pick<DataCollector, 'status' | 'totalExamples'>): StatusTone | 'warning' {
  switch (c.status) {
    case 'planning':
    case 'building':
    case 'running':
    case 'converting':
      return 'running';
    case 'awaiting_approval':
      return 'warning';
    case 'idle':
      return c.totalExamples > 0 ? 'ok' : 'muted';
    case 'failed':
      return 'error';
    default:
      return 'muted';
  }
}

/** One-line explanation of the current status (shown under the status chip). */
export function collectorStatusDetail(c: Pick<DataCollector, 'status' | 'statusDetail' | 'error' | 'entrypoint'>): string {
  if (c.statusDetail && c.statusDetail.trim()) return c.statusDetail.trim();
  switch (c.status) {
    case 'planning':
      return 'Looking for sources that match the description…';
    case 'awaiting_approval':
      return 'Review the sources below and approve the ones the collector may use.';
    case 'building':
      return 'The agent is writing and test-running the collector program…';
    case 'running':
      return 'Fetching new items from the approved sources…';
    case 'converting':
      return 'Turning new items into training examples…';
    case 'idle':
      return c.entrypoint ? 'Waiting for the next run.' : 'Not built yet.';
    case 'failed':
      return c.error?.trim() || 'The last step failed.';
    case 'stopped':
      return 'Stopped. Run it again or tell it what to change.';
  }
}

/** "in 4h", "in 12m" style duration until `at` ("now" when due or overdue). */
export function formatUntil(at: number, now: number, precise = false): string {
  if (!Number.isFinite(at)) return '—';
  const diff = at - now;
  if (diff <= 30_000) return 'now';
  const minutes = Math.ceil(diff / 60_000);
  if (minutes < 60) return `${minutes}m`;
  const hours = Math.floor(minutes / 60);
  const rest = minutes % 60;
  if (hours < 10 && precise && rest > 0) return `${hours}h ${rest}m`;
  if (hours < 48) return `${Math.round(minutes / 60)}h`;
  return `${Math.round(hours / 24)}d`;
}

/** List chip: "COLLECTING · 1,240 EXAMPLES · NEXT IN 4H" (upper-cased by CSS). */
export function collectorChipText(
  c: Pick<DataCollector, 'status' | 'schedule' | 'totalExamples'>,
  now: number,
): string {
  const parts = [collectorStatusLabel(c)];
  const prebuild = c.status === 'planning' || c.status === 'awaiting_approval' || c.status === 'building';
  if (!prebuild || c.totalExamples > 0) {
    parts.push(`${c.totalExamples.toLocaleString('en-US')} example${c.totalExamples === 1 ? '' : 's'}`);
  }
  if (c.schedule.everyHours !== null && c.schedule.nextRunAt !== null && !isCollectorActive(c.status)) {
    const until = formatUntil(c.schedule.nextRunAt, now);
    parts.push(until === 'now' ? 'Next run due' : `Next in ${until}`);
  }
  return parts.join(' · ');
}

// ───────────────────────────── actions ─────────────────────────────

export interface CollectorActions {
  canRun: boolean;
  canStop: boolean;
  canRevise: boolean;
  canApprove: boolean;
  /** why RUN NOW is unavailable (null when it is available) */
  runHint: string | null;
  reviseHint: string | null;
}

export function collectorActions(c: Pick<DataCollector, 'status' | 'entrypoint' | 'plan' | 'sessionId'>): CollectorActions {
  const settled = c.status === 'idle' || c.status === 'failed' || c.status === 'stopped';
  const built = !!c.entrypoint;
  const canRun = settled && built;
  const canRevise = settled && built && !!c.sessionId;
  let runHint: string | null = null;
  if (!canRun) {
    if (isCollectorActive(c.status)) runHint = 'The collector is busy.';
    else if (c.status === 'awaiting_approval') runHint = 'Approve the plan first.';
    else if (!built) runHint = 'The collector program has not been built yet.';
  }
  let reviseHint: string | null = null;
  if (!canRevise) {
    if (isCollectorActive(c.status)) reviseHint = 'Wait until the current step finishes.';
    else if (!built || !c.sessionId) reviseHint = 'Available once the collector has been built.';
  }
  return {
    canRun,
    canStop: isCollectorActive(c.status),
    canRevise,
    canApprove: c.status === 'awaiting_approval' && !!c.plan && c.plan.sources.length > 0,
    runHint,
    reviseHint,
  };
}

// ───────────────────────────── schedule ─────────────────────────────

export const SCHEDULE_CHOICES: { value: number | null; label: string }[] = [
  { value: null, label: 'Off' },
  { value: 1, label: '1h' },
  { value: 6, label: '6h' },
  { value: 24, label: '24h' },
];

/** Standard choices plus a non-standard current value (e.g. 12 h set elsewhere). */
export function scheduleChoices(current: number | null): { value: number | null; label: string }[] {
  if (current === null || SCHEDULE_CHOICES.some((c) => c.value === current)) return SCHEDULE_CHOICES;
  return [...SCHEDULE_CHOICES, { value: current, label: `${current}h` }].sort(
    (a, b) => (a.value ?? -1) - (b.value ?? -1),
  );
}

export function scheduleLabel(everyHours: number | null): string {
  if (everyHours === null || !Number.isFinite(everyHours) || everyHours <= 0) return 'Off';
  if (everyHours === 1) return 'Every hour';
  if (everyHours === 24) return 'Every day';
  if (everyHours % 24 === 0) return `Every ${everyHours / 24} days`;
  return `Every ${everyHours} hours`;
}

// ───────────────────────────── composer ─────────────────────────────

export const DESCRIPTION_MIN = 8;
export const DESCRIPTION_MAX = 4000;
export const MAX_START_URLS = 20;

export const DESCRIBE_EXAMPLES: string[] = [
  'Swedish news headlines with summaries, updated daily',
  'PostgreSQL questions and expert answers',
  'Python bug reports with the fix that solved them',
];

export interface CollectorDraft {
  description: string;
  datasetKind: DatasetKind;
  /** one URL per line (commas and spaces work too) */
  urlsText: string;
  everyHours: number | null;
  /** '' → the server picks (default code model / suggested teacher) */
  builderModel: string;
  teacherModel: string;
}

export function emptyCollectorDraft(kind: DatasetKind = 'chat'): CollectorDraft {
  return { description: '', datasetKind: kind, urlsText: '', everyHours: 24, builderModel: '', teacherModel: '' };
}

/** Splits free text into http(s) URLs (deduplicated, order kept) and entries that aren't valid web addresses. */
export function parseUrlList(text: string): { urls: string[]; invalid: string[] } {
  const urls: string[] = [];
  const invalid: string[] = [];
  for (const raw of text.split(/[\s,]+/)) {
    const entry = raw.trim();
    if (!entry) continue;
    let ok = /^https?:\/\/\S+$/i.test(entry);
    if (ok) {
      try {
        const u = new URL(entry);
        ok = (u.protocol === 'http:' || u.protocol === 'https:') && !!u.hostname;
      } catch {
        ok = false;
      }
    }
    if (!ok) {
      if (!invalid.includes(entry)) invalid.push(entry);
    } else if (!urls.includes(entry)) {
      urls.push(entry);
    }
  }
  return { urls, invalid };
}

export function validateCollectorDraft(d: CollectorDraft): string[] {
  const errors: string[] = [];
  const description = d.description.trim();
  if (description.length > 0 && description.length < DESCRIPTION_MIN) {
    errors.push('Describe the data in a few more words — what it is about and what a good example looks like.');
  }
  if (description.length > DESCRIPTION_MAX) errors.push(`Keep the description under ${DESCRIPTION_MAX.toLocaleString('en-US')} characters.`);
  const { urls, invalid } = parseUrlList(d.urlsText);
  if (invalid.length > 0) {
    errors.push(`Not a web address: ${invalid.slice(0, 3).join(', ')}${invalid.length > 3 ? '…' : ''}`);
  }
  if (urls.length > MAX_START_URLS) errors.push(`Give at most ${MAX_START_URLS} starting URLs.`);
  if (d.everyHours !== null && (!Number.isInteger(d.everyHours) || d.everyHours < 1 || d.everyHours > 24 * 30)) {
    errors.push('The schedule must be between 1 hour and 30 days.');
  }
  return errors;
}

export function canSubmitCollectorDraft(d: CollectorDraft): boolean {
  return d.description.trim().length >= DESCRIPTION_MIN && validateCollectorDraft(d).length === 0;
}

const NAME_FILLER = /^(?:(?:i\s+(?:want|need|would\s+like)|we\s+(?:want|need)|please|collect|gather|find|scrape|fetch|get|give\s+me|build\s+(?:me\s+)?a\s+dataset\s+(?:of|with)|a\s+dataset\s+(?:of|with)|some|lots\s+of|all)\s+)+/i;

/** "Swedish news headlines with summaries, updated daily" → "Swedish news headlines with summaries" */
export function suggestDatasetName(description: string): string {
  const firstClause = description.trim().split(/[.,;:\n(]|\s[–—-]\s/)[0] ?? '';
  let name = firstClause.replace(NAME_FILLER, '').replace(/\s+/g, ' ').trim();
  if (name.length > 60) {
    const cut = name.slice(0, 60);
    const space = cut.lastIndexOf(' ');
    name = (space > 30 ? cut.slice(0, space) : cut).trim();
  }
  if (!name) return 'Collected data';
  return name.charAt(0).toUpperCase() + name.slice(1);
}

/** POST /api/training/collectors body; `datasetId` attaches the collector to an existing dataset. */
export function collectorRequestFromDraft(d: CollectorDraft, datasetId: string | null = null): CreateCollectorRequest {
  const description = d.description.trim();
  const req: CreateCollectorRequest = {
    description,
    datasetKind: d.datasetKind,
    urls: parseUrlList(d.urlsText).urls,
    everyHours: d.everyHours,
    builderModel: d.builderModel || null,
    teacherModel: d.teacherModel || null,
  };
  if (datasetId) req.datasetId = datasetId;
  else req.datasetName = suggestDatasetName(description);
  return req;
}

// ───────────────────────────── plan review ─────────────────────────────

export const SOURCE_KIND_META: Record<CollectorSourceKind, { label: string; description: string }> = {
  huggingface: { label: 'Hugging Face', description: 'Public dataset on the Hugging Face Hub' },
  website: { label: 'Website', description: 'Public web pages or documentation' },
  api: { label: 'Public API', description: 'Open API without a login' },
  rss: { label: 'RSS feed', description: 'News or blog feed' },
  synthetic: { label: 'Synthetic', description: 'Generated by the teacher model' },
  local_folder: { label: 'Local folder', description: 'Files on this computer' },
};

export function sourceKindLabel(kind: string): string {
  return (SOURCE_KIND_META as Record<string, { label: string } | undefined>)[kind]?.label ?? kind;
}

/** Sources pre-selected in the review: the plan's `approved` flags, or all sources when none is flagged. */
export function initialApproval(plan: CollectorPlan | null): string[] {
  if (!plan) return [];
  const flagged = plan.sources.filter((s) => s.approved).map((s) => s.id);
  return flagged.length > 0 ? flagged : plan.sources.map((s) => s.id);
}

export function toggleId(ids: readonly string[], id: string): string[] {
  return ids.includes(id) ? ids.filter((x) => x !== id) : [...ids, id];
}

/** Sum of the known item estimates of the selected sources; `unknown` counts sources without an estimate. */
export function planEstimate(sources: readonly CollectorPlanSource[], selected: readonly string[]): { items: number; unknown: number } {
  let items = 0;
  let unknown = 0;
  for (const s of sources) {
    if (!selected.includes(s.id)) continue;
    if (typeof s.estimatedItems === 'number' && Number.isFinite(s.estimatedItems) && s.estimatedItems >= 0) items += s.estimatedItems;
    else unknown++;
  }
  return { items, unknown };
}

export function formatEstimate(n: number | null | undefined): string {
  if (n === null || n === undefined || !Number.isFinite(n) || n < 0) return 'unknown';
  return `≈ ${Math.round(n).toLocaleString('en-US')} items`;
}

/** True when a source target is a web address that can be opened in the system browser. */
export function isWebTarget(target: string): boolean {
  return /^https?:\/\/\S+$/i.test(target.trim());
}

// ───────────────────────────── runs ─────────────────────────────

export const RUN_TRIGGER_LABELS: Record<CollectorRun['trigger'], string> = {
  build: 'Test run',
  manual: 'Manual',
  schedule: 'Scheduled',
};

export function runTone(status: CollectorRun['status']): StatusTone {
  switch (status) {
    case 'running':
    case 'converting':
      return 'running';
    case 'completed':
      return 'ok';
    case 'failed':
      return 'error';
    default:
      return 'muted';
  }
}

export function runStatusLabel(status: CollectorRun['status']): string {
  return status.charAt(0).toUpperCase() + status.slice(1);
}

export function runDurationMs(run: Pick<CollectorRun, 'startedAt' | 'endedAt'>, now: number): number {
  return Math.max(0, (run.endedAt ?? now) - run.startedAt);
}

/** Newest first (the contract stores runs newest last). */
export function runsNewestFirst(runs: readonly CollectorRun[]): CollectorRun[] {
  return [...runs].sort((a, b) => b.startedAt - a.startedAt);
}

/** The run in progress, if any. */
export function currentRun(c: Pick<DataCollector, 'runs'>): CollectorRun | null {
  for (let i = c.runs.length - 1; i >= 0; i--) {
    const r = c.runs[i];
    if (r.endedAt === null && (r.status === 'running' || r.status === 'converting')) return r;
  }
  return null;
}

export function lastFinishedRun(c: Pick<DataCollector, 'runs'>): CollectorRun | null {
  let best: CollectorRun | null = null;
  for (const r of c.runs) if (r.endedAt !== null && (!best || r.startedAt > best.startedAt)) best = r;
  return best;
}

// ───────────────────────────── collectors per dataset ─────────────────────────────

/** Newest collector of a dataset (collectors are kept newest first). */
export function collectorOfDataset(collectors: readonly DataCollector[], datasetId: string): DataCollector | null {
  let found: DataCollector | null = null;
  for (const c of collectors) if (c.datasetId === datasetId && (!found || c.createdAt > found.createdAt)) found = c;
  return found;
}

// ───────────────────────────── examples by source ─────────────────────────────

/** Value of `?source=` for GET /datasets/:id/examples: the source kind, or `collector:<id>` for a collector. */
export function exampleSourceKey(src: DatasetSource): string {
  return src.kind === 'collector' ? `collector:${src.collectorId}` : src.kind;
}

const SOURCE_FILTER_LABELS: Record<string, string> = {
  folder: 'Folder',
  sessions: 'Chat sessions',
  huggingface: 'Hugging Face',
  synthetic: 'Synthetic',
  urls: 'Web pages',
  upload: 'Upload',
  manual: 'Manual',
  collector: 'Collector',
};

/** Filter choices for the examples table (one per distinct source key); empty when there is nothing to filter. */
export function exampleSourceOptions(dataset: Pick<DatasetInfo, 'sources'>): { key: string; label: string }[] {
  const out: { key: string; label: string }[] = [];
  const collectorCount = new Set(dataset.sources.filter((s) => s.kind === 'collector').map(exampleSourceKey)).size;
  let collectorIndex = 0;
  for (const src of dataset.sources) {
    const key = exampleSourceKey(src);
    if (out.some((o) => o.key === key)) continue;
    let label = SOURCE_FILTER_LABELS[src.kind] ?? src.kind;
    if (src.kind === 'collector' && collectorCount > 1) label = `${label} ${++collectorIndex}`;
    out.push({ key, label });
  }
  return out.length > 1 || out.some((o) => o.key.startsWith('collector:')) ? out : [];
}
