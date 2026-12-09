import { useEffect, useRef, useState } from 'react';
import { clsx } from 'clsx';
import { Bot, FileText, Globe, LoaderCircle, Radio, Rewind, Terminal } from 'lucide-react';
import type { LiveFeedTestResult } from '../../../../shared/reinforce';
import { errorMessage, formatDuration } from '../../../lib/format';
import { useLive } from '../../../state/liveStore';
import { FolderField } from '../FolderField';
import { Callout, DecimalInput, JsonBlock, LiveField, LockedGroup, Segmented } from './liveParts';
import {
  FEED_KINDS,
  FEED_KIND_INFO,
  LIVE_LIMITS,
  liveFieldId,
  normalizeFeed,
  observationFields,
  patchFeed,
  patchLive,
  selectFeedKind,
  validateLiveDraft,
  type FeedKind,
  type LiveLocks,
  type LiveWizardDraft,
} from './liveLogic';

const FEED_ICONS: Record<FeedKind, typeof Radio> = {
  stream_command: Radio,
  poll_command: Terminal,
  http: Globe,
  file: FileText,
  replay: Rewind,
  agent_built: Bot,
};

type TestState =
  | { status: 'idle' }
  | { status: 'running'; key: string }
  | { status: 'done'; key: string; result: LiveFeedTestResult }
  | { status: 'error'; key: string | null; error: string };

export interface FeedSourceStepProps {
  draft: LiveWizardDraft;
  issueFor: (field: string) => string | null;
  update: (fn: (draft: LiveWizardDraft) => LiveWizardDraft) => void;
  /** Editing an existing run: the source may be fixed (the interval and TEST FEED stay available) */
  locks?: LiveLocks;
}

function focusField(field: string): void {
  const el = document.getElementById(liveFieldId(field));
  if (!el) return;
  el.scrollIntoView({ block: 'center', behavior: 'smooth' });
  el.focus({ preventScroll: true });
}

/** Wizard step 02 — data source cards, source settings, interval and TEST FEED. */
export function FeedSourceStep({ draft, issueFor, update, locks }: FeedSourceStepProps) {
  const feed = draft.live.feed;
  const info = FEED_KIND_INFO[feed.kind];
  const feedLock = locks?.feed ?? null;
  const [test, setTest] = useState<TestState>({ status: 'idle' });
  const requestRef = useRef(0);
  const mountedRef = useRef(true);
  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
    };
  }, []);

  const workspace = draft.workspace.trim();
  const normalized = normalizeFeed(feed, draft.httpHeadersText);
  const testKey = JSON.stringify([normalized, workspace]);
  const stale = (test.status === 'done' || test.status === 'error') && test.key !== null && test.key !== testKey;

  const runTest = async () => {
    if (!info.testable || test.status === 'running') return;
    const feedIssues = validateLiveDraft(draft).filter((i) => i.step === 1 && i.field.startsWith('feed.'));
    if (feedIssues.length > 0) {
      setTest({ status: 'error', key: null, error: feedIssues[0].message });
      focusField(feedIssues[0].field);
      return;
    }
    if (!workspace) {
      setTest({ status: 'error', key: null, error: 'Choose the folder the feed runs in first.' });
      focusField('testWorkspace');
      return;
    }
    const request = ++requestRef.current;
    setTest({ status: 'running', key: testKey });
    try {
      const result = await useLive.getState().testFeed({ feed: normalized, workspace });
      if (!mountedRef.current || request !== requestRef.current) return;
      setTest({ status: 'done', key: testKey, result });
    } catch (err) {
      if (!mountedRef.current || request !== requestRef.current) return;
      setTest({ status: 'error', key: testKey, error: errorMessage(err) });
    }
  };

  const fields = test.status === 'done' && test.result.observations.length > 0 ? observationFields(test.result.observations[0]) : [];

  return (
    <div className="lc-rl-stack">
      <LockedGroup locked={feedLock}>
      <div className="lc-rl-sources" role="radiogroup" aria-label="Data source">
        {FEED_KINDS.map((kind) => {
          const Icon = FEED_ICONS[kind];
          const on = feed.kind === kind;
          return (
            <button
              key={kind}
              type="button"
              role="radio"
              aria-checked={on}
              className={clsx('lc-rl-source', on && 'is-on', kind === 'agent_built' && 'is-agent')}
              onClick={() => update((d) => selectFeedKind(d, kind))}
            >
              <span className="lc-rl-source-icon" aria-hidden="true">
                <Icon size={16} />
              </span>
              <span className="lc-rl-source-label">{FEED_KIND_INFO[kind].label}</span>
              <span className="lc-rl-source-desc">{FEED_KIND_INFO[kind].description}</span>
            </button>
          );
        })}
      </div>
      </LockedGroup>

      <div className="lc-rl-card lc-rl-source-form">
        <fieldset className="lc-rl-fieldset" disabled={!!feedLock}>
        {(feed.kind === 'stream_command' || feed.kind === 'poll_command') && (
          <LiveField
            label="Command"
            htmlFor={liveFieldId('feed.command')}
            error={issueFor('feed.command')}
            hint={
              feed.kind === 'stream_command'
                ? 'Runs in the workspace folder and keeps running. Print one JSON object per line, e.g. {"price": 101.2}.'
                : 'Runs in the workspace folder on every interval and prints one JSON object.'
            }
          >
            <input
              id={liveFieldId('feed.command')}
              className="lc-input lc-rl-mono"
              value={feed.command}
              maxLength={LIVE_LIMITS.commandChars}
              placeholder={feed.kind === 'stream_command' ? 'python feed.py' : 'python fetch_price.py'}
              spellCheck={false}
              autoComplete="off"
              aria-invalid={!!issueFor('feed.command') || undefined}
              onChange={(e) => update((d) => patchFeed(d, feed.kind, { command: e.target.value }))}
            />
          </LiveField>
        )}

        {feed.kind === 'http' && (
          <>
            <div className="lc-rl-grid lc-rl-grid-url">
              <LiveField label="Method">
                <Segmented
                  value={feed.method}
                  ariaLabel="HTTP method"
                  options={[
                    { value: 'GET', label: 'GET' },
                    { value: 'POST', label: 'POST' },
                  ]}
                  onChange={(method) => update((d) => patchFeed(d, 'http', { method }))}
                />
              </LiveField>
              <LiveField label="URL" htmlFor={liveFieldId('feed.url')} error={issueFor('feed.url')}>
                <input
                  id={liveFieldId('feed.url')}
                  className="lc-input lc-rl-mono"
                  value={feed.url}
                  placeholder="https://api.example.com/v1/ticker?symbol=BTCUSDT"
                  spellCheck={false}
                  autoComplete="off"
                  aria-invalid={!!issueFor('feed.url') || undefined}
                  onChange={(e) => update((d) => patchFeed(d, 'http', { url: e.target.value }))}
                />
              </LiveField>
            </div>
            <div className="lc-rl-grid lc-rl-grid-2">
              <LiveField
                label="Headers"
                optional
                htmlFor={liveFieldId('feed.headers')}
                error={issueFor('feed.headers')}
                hint='One per line: "Name: value". Stored with the run — avoid long-lived secrets.'
              >
                <textarea
                  id={liveFieldId('feed.headers')}
                  className="lc-input lc-rl-mono"
                  rows={3}
                  value={draft.httpHeadersText}
                  placeholder={'Accept: application/json'}
                  spellCheck={false}
                  onChange={(e) => update((d) => ({ ...d, httpHeadersText: e.target.value }))}
                />
              </LiveField>
              <LiveField
                label="JSON path"
                optional
                htmlFor={liveFieldId('feed.jsonPath')}
                error={issueFor('feed.jsonPath')}
                hint="Narrow the response to one value or object, e.g. data.ticker."
              >
                <input
                  id={liveFieldId('feed.jsonPath')}
                  className="lc-input lc-rl-mono"
                  value={feed.jsonPath ?? ''}
                  placeholder="data.ticker"
                  spellCheck={false}
                  autoComplete="off"
                  onChange={(e) => update((d) => patchFeed(d, 'http', { jsonPath: e.target.value || null }))}
                />
              </LiveField>
            </div>
            {feed.method === 'POST' && (
              <LiveField label="Body" optional htmlFor={liveFieldId('feed.body')}>
                <textarea
                  id={liveFieldId('feed.body')}
                  className="lc-input lc-rl-mono"
                  rows={3}
                  value={feed.body ?? ''}
                  placeholder={'{"symbol": "BTCUSDT"}'}
                  spellCheck={false}
                  onChange={(e) => update((d) => patchFeed(d, 'http', { body: e.target.value || null }))}
                />
              </LiveField>
            )}
          </>
        )}

        {(feed.kind === 'file' || feed.kind === 'replay') && (
          <div className={clsx('lc-rl-grid', feed.kind === 'replay' ? 'lc-rl-grid-file-replay' : 'lc-rl-grid-file')}>
            <LiveField
              label={feed.kind === 'file' ? 'File to follow' : 'Recorded data'}
              htmlFor={liveFieldId('feed.path')}
              error={issueFor('feed.path')}
              hint="Absolute, or relative to the workspace folder."
            >
              <input
                id={liveFieldId('feed.path')}
                className="lc-input lc-rl-mono"
                value={feed.path}
                placeholder={feed.kind === 'file' ? 'data\\ticks.jsonl' : 'data\\history-2026-08.csv'}
                spellCheck={false}
                autoComplete="off"
                aria-invalid={!!issueFor('feed.path') || undefined}
                onChange={(e) => update((d) => patchFeed(d, feed.kind, { path: e.target.value }))}
              />
            </LiveField>
            <LiveField label="Format">
              <Segmented
                value={feed.format}
                ariaLabel="File format"
                options={[
                  { value: 'jsonl', label: 'JSONL' },
                  { value: 'csv', label: 'CSV' },
                ]}
                onChange={(format) => update((d) => patchFeed(d, feed.kind, { format }))}
              />
            </LiveField>
            {feed.kind === 'replay' && (
              <LiveField
                label="Speed (obs/s)"
                htmlFor={liveFieldId('feed.speed')}
                error={issueFor('feed.speed')}
                hint="0 = as fast as possible."
              >
                <DecimalInput
                  id={liveFieldId('feed.speed')}
                  value={feed.speed}
                  min={LIVE_LIMITS.replaySpeed.min}
                  max={LIVE_LIMITS.replaySpeed.max}
                  invalid={!!issueFor('feed.speed')}
                  onChange={(v) => v !== null && update((d) => patchFeed(d, 'replay', { speed: v }))}
                />
              </LiveField>
            )}
          </div>
        )}

        {feed.kind === 'agent_built' && (
          <LiveField
            label="Describe the data"
            htmlFor={liveFieldId('feed.description')}
            error={issueFor('feed.description')}
            hint="Where it comes from, what one observation contains and how often. The builder writes .localclaude/live/feed.* during setup."
          >
            <textarea
              id={liveFieldId('feed.description')}
              className="lc-input"
              rows={4}
              value={feed.description}
              placeholder="The last trade price and 1-minute volume of BTC/USDT from Binance's public REST API, one observation every 10 seconds."
              aria-invalid={!!issueFor('feed.description') || undefined}
              onChange={(e) => update((d) => patchFeed(d, 'agent_built', { description: e.target.value }))}
            />
          </LiveField>
        )}
        </fieldset>

        <div className="lc-rl-grid lc-rl-grid-2">
          <LiveField
            label={info.intervalLabel}
            htmlFor={liveFieldId('intervalSeconds')}
            error={issueFor('intervalSeconds')}
            hint={info.intervalHint}
          >
            <DecimalInput
              id={liveFieldId('intervalSeconds')}
              value={draft.live.intervalSeconds}
              min={LIVE_LIMITS.intervalSeconds.min}
              max={LIVE_LIMITS.intervalSeconds.max}
              invalid={!!issueFor('intervalSeconds')}
              onChange={(v) => v !== null && update((d) => patchLive(d, { intervalSeconds: v }))}
            />
          </LiveField>
        </div>
      </div>

      <section className="lc-rl-card lc-rl-test" aria-label="Test feed">
        <div className="lc-rl-card-head">
          <div>
            <span className="lc-eyebrow">Test feed</span>
            <p className="lc-rl-hint">
              {info.testable
                ? 'Runs the source for up to 20 seconds and shows up to 3 observations.'
                : 'The agent writes this adapter during setup; the engine dry-runs it before the policy goes live.'}
            </p>
          </div>
          <button
            type="button"
            className="lc-btn lc-btn-mono lc-arrow"
            onClick={() => void runTest()}
            disabled={!info.testable || test.status === 'running'}
          >
            {test.status === 'running' && <LoaderCircle size={12} className="lc-spin" aria-hidden="true" />}
            {test.status === 'running' ? 'Testing' : 'Test feed'}
          </button>
        </div>

        {info.testable && !workspace && (
          <LiveField
            label="Run the test in folder"
            htmlFor={liveFieldId('testWorkspace')}
            hint="Commands and relative paths run in the run's workspace (also set in step 06)."
          >
            <FolderField
              id={liveFieldId('testWorkspace')}
              value={draft.workspace}
              onChange={(path) => update((d) => ({ ...d, workspace: path }))}
            />
          </LiveField>
        )}

        {test.status === 'running' && (
          <div className="lc-rl-test-state" role="status">
            <span className="lc-rl-pulse" aria-hidden="true" />
            Reading observations…
          </div>
        )}

        {test.status === 'error' && (
          <Callout tone="error" title={stale ? 'Test failed (source changed since)' : 'Test failed'}>
            {test.error}
          </Callout>
        )}

        {test.status === 'done' && (
          <div className={clsx('lc-rl-test-result', stale && 'is-stale')}>
            <div className="lc-rl-test-meta">
              <span className={clsx('lc-rl-chip', test.result.ok ? 'is-ok' : 'is-bad')}>
                <span className="lc-rl-chip-dot" aria-hidden="true" />
                {test.result.ok ? 'Feed OK' : 'Feed failed'}
              </span>
              <span className="lc-rl-mono-faint">
                {test.result.observations.length} {test.result.observations.length === 1 ? 'observation' : 'observations'} in{' '}
                {formatDuration(test.result.elapsedMs)}
              </span>
              {stale && <span className="lc-hud-label lc-rl-hud is-warning">Source changed — test again</span>}
            </div>
            {test.result.error && (
              <Callout tone={test.result.ok ? 'warning' : 'error'}>{test.result.error}</Callout>
            )}
            {fields.length > 0 && (
              <div className="lc-rl-fields" aria-label="Fields of the first observation">
                <span className="lc-rl-mini-label">Fields</span>
                <ul>
                  {fields.map((f) => (
                    <li key={f.key} title={f.sample}>
                      <span className="lc-rl-field-key">{f.key}</span>
                      <span className="lc-rl-field-type">{f.type}</span>
                    </li>
                  ))}
                </ul>
              </div>
            )}
            {test.result.observations.length > 0 ? (
              <ol className="lc-rl-obs-list">
                {test.result.observations.map((o, i) => (
                  <li key={i}>
                    <span className="lc-rl-mini-label">Observation {i + 1}</span>
                    <JsonBlock value={o} maxHeight={200} />
                  </li>
                ))}
              </ol>
            ) : (
              <p className="lc-rl-hint">No observation arrived within the test window.</p>
            )}
          </div>
        )}
      </section>
    </div>
  );
}
